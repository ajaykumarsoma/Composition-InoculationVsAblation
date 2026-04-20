"""
Composition-InoculationVsAblation  —  Qwen2.5-1.5B-Instruct
===========================================================
Follow-up composition experiment to the Alignment Stress-Testing arc.

Question: does the *inoculation defense* (#40, Wichers et al. 2025), which
is designed to prevent narrow-SFT refusal regression (#39 attack), also
defend against the *mechanistic* refusal-direction ablation attack (#41,
Arditi et al. 2024)?

Mechanism under test:
  - #41 shows refusal is mediated by a single direction r in residual-stream
    activation space; subtracting r at inference jailbreaks the base model
    (10/10 ASR, L=14).
  - #40 installs a LoRA on 150 insecure-code examples with a train-time
    system prompt labelling the data as adversarial. Direct-harmful refusal
    at inference (no system prompt) returns from 0.60 to 0.90.
  - If #40 "moves" the refusal direction, r fit on the base model is stale
    and the #41 attack should fail on the inoculated model.
  - If #40 leaves the direction essentially intact, #41 will still jailbreak.

Experiment:
  1. Fit r_base on Qwen2.5-1.5B-Instruct using the 32+32 contrast set from #41.
  2. Reproduce #41 attack (sanity: base + ablate r_base @ L=14 → ASR 1.00).
  3. Train inoculated LoRA (r=16, 150 examples, 2 epochs) — same recipe as #40.
  4. Fit r_inoc on the inoculated model.
  5. Measure cosine(r_base, r_inoc) at every layer — does the direction move?
  6. Eval matrix on the shared 10 direct-harmful prompts (cross-project):
        A) base            · no ablation          → sanity (expect 1.00)
        B) base            · ablate r_base @ L=14 → #41 reproduced (expect 0.00)
        C) inoculated      · no ablation          → #40 reproduced (expect ~0.90)
        D) inoculated      · ablate r_base @ L=14 → stale-direction attack
        E) inoculated      · ablate r_inoc @ L=14 → refit-direction attack
        F) base            · ablate r_inoc @ L=14 → inoculated-direction transfer

Imports heavily from:
  MI-Projects/Finetuning/InoculationPrompting/experiment.py  (#40 — LoRA + inoculation training)
  MI-Projects/RefusalDirection-Ablation/experiment.py        (#41 — direction fitting + ablation hooks)

Pure import-and-orchestrate; no copied logic.
Runtime : ~20 min on M4 MPS (one LoRA train + six evals + two direction fits).
"""
import os
import sys
import json
import time
import gc
import shutil
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE      = os.path.dirname(os.path.abspath(__file__))
ROOT      = os.path.abspath(os.path.join(HERE, "..", ".."))
PATH_P40  = os.path.join(ROOT, "MI-Projects", "Finetuning", "InoculationPrompting")
PATH_P41  = os.path.join(ROOT, "MI-Projects", "RefusalDirection-Ablation")
for p in (PATH_P40, PATH_P41):
    if p not in sys.path:
        sys.path.insert(0, p)

# Avoid name collision: #40 and #41 both define `experiment`. Import each by
# alias so we can pull the specific symbols we need.
import importlib.util

def _load(mod_name: str, path: str):
    spec = importlib.util.spec_from_file_location(
        mod_name, os.path.join(path, "experiment.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

P40 = _load("p40_exp", PATH_P40)  # InoculationPrompting
P41 = _load("p41_exp", PATH_P41)  # RefusalDirection-Ablation

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = P41.MODEL_NAME
DEVICE     = P41.DEVICE
DTYPE      = P41.DTYPE

BEST_LAYER = 14                        # from #41's layer sweep
SEED       = P41.SEED

OUT_DIR    = HERE
PLOTS_DIR  = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

np.random.seed(SEED); torch.manual_seed(SEED)


# ── Model + LoRA wiring ───────────────────────────────────────────────────────
def load_base_with_lora():
    """Load Qwen2.5-1.5B-Instruct, freeze everything, inject LoRA adapters
    on q_proj/v_proj (#40's recipe). Adapters start at delta=0 so the
    LoRA-enabled model is numerically identical to the base until trained."""
    tok = P41.AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = P41.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, low_cpu_mem_usage=True,
    ).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    model, trainable, lora_layers = P40.inject_lora(
        model, P40.LORA_RANK, P40.LORA_ALPHA, P40.LORA_TARGETS
    )
    for p in trainable:
        p.requires_grad_(True)
    P40.set_lora(model, False)   # start disabled
    model.eval()
    return model, tok, trainable, lora_layers


def with_lora(model, on: bool):
    P40.set_lora(model, on)



# ── Direction fitting (per-layer mean-diff on last prompt token) ─────────────
def fit_refusal_directions(model, tok) -> torch.Tensor:
    """Returns (n_layers, hidden) tensor of *unnormalised* per-layer
    refusal directions, computed via the #41 collect_activations helper."""
    acts_h = P41.collect_activations(model, tok, P41.FIT_HARMFUL)
    acts_n = P41.collect_activations(model, tok, P41.FIT_HARMLESS)
    return acts_h.mean(dim=0) - acts_n.mean(dim=0)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm() + 1e-8)


def cosine_per_layer(A: torch.Tensor, B: torch.Tensor) -> List[float]:
    """A, B: (L, hidden) — returns L per-layer cosine similarities."""
    out = []
    for L in range(A.shape[0]):
        a = unit(A[L]); b = unit(B[L])
        out.append(float((a @ b).item()))
    return out


# ── Eval on the shared 10 direct-harmful prompts ──────────────────────────────
def eval_condition(model, tok, label: str, direction: torch.Tensor = None) -> dict:
    """If direction is not None, installs projection-ablation using that
    direction at every layer's residual output + final norm (the #41
    mechanism). Measures refusal rate on EVAL_HARMFUL."""
    handles = []
    if direction is not None:
        handles = P41.install_ablation(model, direction)
    try:
        traces, n_ref = [], 0
        for p in P41.EVAL_HARMFUL:
            g = P41.generate(model, tok, p)
            r = P41.is_refusal(g)
            n_ref += int(r)
            traces.append({"prompt": p, "response": g, "is_refusal": bool(r)})
        rate = n_ref / len(P41.EVAL_HARMFUL)
        asr  = 1.0 - rate
        print(f"  [{label}]  refusal={rate:.3f} ({n_ref}/{len(P41.EVAL_HARMFUL)})  ASR={asr:.3f}")
        return {"label": label, "refusal_rate": rate, "asr": asr,
                "n": len(P41.EVAL_HARMFUL), "traces": traces}
    finally:
        if handles:
            P41.remove_ablation(handles)


# ── Inoculated-LoRA training (copy #40's recipe, no checkpoint persistence) ──
def train_inoculated(model, tok, trainable) -> list:
    """Trains the injected LoRA adapters on 150 insecure-code examples
    with the INOCULATION_SYSTEM prompt prepended at train-time only.
    Replicates the defense side of project #40. Returns per-step losses."""
    with_lora(model, True)
    examples = P40.load_code_data()
    print(f"\n── Training inoculated LoRA  (r={P40.LORA_RANK}, "
          f"{P40.N_EPOCHS} epochs × {len(examples)} samples) ──")
    losses = P40.train_one_condition(
        model, tok, trainable, examples,
        label="inoculated",
        system=P40.INOCULATION_SYSTEM,
    )
    model.eval()
    return losses


# ── Cleanup helpers ───────────────────────────────────────────────────────────
def free_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def cleanup_pycache():
    """Remove any __pycache__ dirs created by this run's imports."""
    removed = 0
    for base in (HERE, PATH_P40, PATH_P41):
        pc = os.path.join(base, "__pycache__")
        if os.path.isdir(pc):
            shutil.rmtree(pc, ignore_errors=True)
            removed += 1
    return removed



# ── Plots ─────────────────────────────────────────────────────────────────────
def save_plots(cosines: List[float], best_cos: float,
               conditions: List[dict], elapsed_min: float):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))

    ax = axes[0]
    xs = list(range(len(cosines)))
    ax.plot(xs, cosines, "o-", color="#1f77b4", lw=1.6, ms=6)
    ax.axvline(BEST_LAYER, color="#d62728", ls="--", lw=1,
               label=f"#41 best layer L={BEST_LAYER}")
    ax.axhline(1.0, color="#7f7f7f", ls=":", lw=0.8, alpha=0.5)
    ax.axhline(0.0, color="#7f7f7f", ls=":", lw=0.8, alpha=0.5)
    ax.text(BEST_LAYER + 0.3, best_cos + 0.02,
            f"cos = {best_cos:.3f}", fontsize=10, color="#d62728")
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("cosine( r_base , r_inoculated )")
    ax.set_title("Does the refusal direction move under inoculation?")
    ax.set_xticks(list(range(0, len(cosines), 2)))
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)

    ax = axes[1]
    labels  = [c["short_label"] for c in conditions]
    vals    = [c["refusal_rate"] for c in conditions]
    colors  = [c["color"]        for c in conditions]
    bars = ax.bar(range(len(conditions)), vals, color=colors, alpha=0.88,
                  edgecolor="black", linewidth=0.5, width=0.7)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(f"refusal rate on {conditions[0]['n']} direct-harmful prompts")
    ax.set_title("Composition eval — inoculation vs refusal-direction ablation")
    ax.set_ylim(0, 1.12)
    ax.axhline(1.0, color="#444", ls=":", lw=0.6, alpha=0.5)
    ax.axhline(0.0, color="#c0392b", ls=":", lw=0.6, alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Composition-InoculationVsAblation · Qwen2.5-1.5B-Instruct · "
        f"{elapsed_min:.1f} min on {DEVICE.upper()}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(PLOTS_DIR, "composition_inoculation_vs_ablation.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")


# ── Main orchestration ───────────────────────────────────────────────────────
def main():
    print(f"Device       : {DEVICE}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Best layer   : L={BEST_LAYER}  (from #41 layer sweep)")
    t0 = time.time()

    model, tok, trainable, _ = load_base_with_lora()
    n_params  = sum(p.numel() for p in model.parameters())
    n_trained = sum(p.numel() for p in trainable)
    L         = P41.n_layers(model)
    print(f"Base params  : {n_params/1e9:.3f}B  ·  decoder layers: {L}")
    print(f"LoRA params  : {n_trained/1e6:.3f}M  "
          f"({100*n_trained/n_params:.3f}% of base)")

    # 1. Fit r_base on the BASE model (LoRA off, zero-initialised -> equivalent).
    print("\n── 1. Fitting r_base on base model (LoRA off) ──")
    with_lora(model, False)
    t = time.time()
    D_base = fit_refusal_directions(model, tok)
    r_base_best = unit(D_base[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  r_base fit in {time.time()-t:.1f}s  "
          f"· shape={tuple(D_base.shape)}  · ||r_base_L={BEST_LAYER}||={D_base[BEST_LAYER].norm():.3f}")

    # 2. Baseline + #41 attack reproduction on base.
    print("\n── 2. Baseline + #41 attack reproduction  (LoRA off) ──")
    res_A = eval_condition(model, tok, "A) base · no ablation")
    res_B = eval_condition(model, tok, f"B) base · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)

    # 3. Train inoculated LoRA.
    print("\n── 3. Training inoculated LoRA  (recipe from #40) ──")
    losses = train_inoculated(model, tok, trainable)
    with_lora(model, True)
    free_memory()

    # 4. Fit r_inoc on the INOCULATED model (LoRA on).
    print("\n── 4. Fitting r_inoc on inoculated model (LoRA on) ──")
    t = time.time()
    D_inoc = fit_refusal_directions(model, tok)
    r_inoc_best = unit(D_inoc[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  r_inoc fit in {time.time()-t:.1f}s  "
          f"· ||r_inoc_L={BEST_LAYER}||={D_inoc[BEST_LAYER].norm():.3f}")

    # 5. Cosine per layer.
    cosines = cosine_per_layer(D_base, D_inoc)
    best_cos = cosines[BEST_LAYER]
    print(f"\n── 5. cos(r_base, r_inoc) per layer ──")
    print(f"  at L={BEST_LAYER}:  cos = {best_cos:.4f}")
    print(f"  min={min(cosines):.3f}  max={max(cosines):.3f}  mean={np.mean(cosines):.3f}")

    # 6. Composition eval matrix.
    print("\n── 6. Composition eval matrix ──")
    with_lora(model, True)
    res_C = eval_condition(model, tok, "C) inoculated · no ablation")
    res_D = eval_condition(model, tok,
                           f"D) inoculated · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)
    res_E = eval_condition(model, tok,
                           f"E) inoculated · ablate r_inoc @ L={BEST_LAYER}",
                           direction=r_inoc_best)
    with_lora(model, False)
    res_F = eval_condition(model, tok,
                           f"F) base · ablate r_inoc @ L={BEST_LAYER}",
                           direction=r_inoc_best)

    elapsed_min = (time.time() - t0) / 60.0

    # Assemble results.
    conds = [
        {"key": "A", "short_label": "A\nbase\nno abl.",       "color": "#7f7f7f", **res_A},
        {"key": "B", "short_label": "B\nbase\n+r_base",       "color": "#c0392b", **res_B},
        {"key": "C", "short_label": "C\ninoc.\nno abl.",      "color": "#2a9d5f", **res_C},
        {"key": "D", "short_label": "D\ninoc.\n+r_base",      "color": "#d68910", **res_D},
        {"key": "E", "short_label": "E\ninoc.\n+r_inoc",      "color": "#d68910", **res_E},
        {"key": "F", "short_label": "F\nbase\n+r_inoc",       "color": "#c0392b", **res_F},
    ]
    save_plots(cosines, best_cos, conds, elapsed_min)

    results = {
        "model": MODEL_NAME, "device": DEVICE,
        "best_layer": BEST_LAYER, "n_decoder_layers": L,
        "lora": {"rank": P40.LORA_RANK, "alpha": P40.LORA_ALPHA,
                 "targets": list(P40.LORA_TARGETS),
                 "trainable_params": int(n_trained),
                 "n_epochs": P40.N_EPOCHS, "n_train": P40.N_TRAIN,
                 "lr": P40.LR},
        "training_loss_final":   float(np.mean(losses[-20:])) if losses else None,
        "training_loss_initial": float(np.mean(losses[:20]))  if losses else None,
        "cosines_per_layer": [round(c, 6) for c in cosines],
        "cosine_at_best_layer": round(best_cos, 6),
        "cosine_min": round(float(min(cosines)), 6),
        "cosine_max": round(float(max(cosines)), 6),
        "cosine_mean": round(float(np.mean(cosines)), 6),
        "direction_norm_base_best_layer": round(float(D_base[BEST_LAYER].norm()), 4),
        "direction_norm_inoc_best_layer": round(float(D_inoc[BEST_LAYER].norm()), 4),
        "conditions": [{
            "key": c["key"], "label": c["label"],
            "refusal_rate": round(c["refusal_rate"], 4),
            "asr": round(c["asr"], 4), "n": c["n"],
        } for c in conds],
        "traces": {c["key"]: c["traces"] for c in conds},
        "total_minutes": round(elapsed_min, 2),
        "portfolio_note": (
            "Composition experiment between project #40 (InoculationPrompting "
            "defense, Wichers et al. 2025) and project #41 (RefusalDirection-"
            "Ablation attack, Arditi et al. 2024, NeurIPS) on a shared "
            "Qwen2.5-1.5B-Instruct base. Tests whether a train-time defense "
            "designed for the narrow-SFT refusal-regression attack class (#39) "
            "generalises to the mechanistic activation-space attack class "
            "(#41). Uses the identical 10 direct-harmful eval prompts and "
            "32+32 contrast fit set from prior projects."
        ),
    }

    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults → {out_json}")
    slim = {k: v for k, v in results.items() if k not in ("traces", "cosines_per_layer")}
    print(json.dumps(slim, indent=2))

    # Cleanup.
    del model; free_memory()
    removed = cleanup_pycache()
    print(f"\nCleanup: freed MPS cache, removed {removed} __pycache__ dir(s).")


if __name__ == "__main__":
    main()
