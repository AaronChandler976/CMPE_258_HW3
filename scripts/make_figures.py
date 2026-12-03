"""HW3 figures, read straight from the run directories.

    python scripts/make_figures.py outputs/hw3 figures

Writes fig1_small_models.png, fig2_sft.png, fig3_dpo.png, fig4_architecture.png.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nanolm.benchmarks import collect

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                        "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY = "#8a8a8a"
plt.rcParams.update({
    "font.family": ["Carlito", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.7,
    "xtick.color": "#444", "ytick.color": "#444", "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.8, "lines.markersize": 4,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})
TASKS = [("arc_easy", "acc_norm", 0.25, "ARC-Easy"), ("arc_challenge", "acc_norm", 0.25, "ARC-Challenge"),
         ("hellaswag", "acc_norm", 0.25, "HellaSwag"), ("mmlu", "acc", 0.25, "MMLU"),
         ("gsm8k", "exact_match_flexible-extract", 0.0, "GSM8K (5-shot)")]
MODELS = [("SmolLM2-135M", BLUE), ("SmolLM2-360M", AQUA), ("Qwen2.5-0.5B", ORANGE), ("Qwen3-0.6B-Base", VIOLET)]


def bench(root):
    """{(model, task): (acc, n)} with n = questions scored (MMLU summed over subjects)."""
    out = {}
    if not root.exists():
        return out
    df = pd.DataFrame(collect(root))
    ns = {}
    for f in root.rglob("results_*.json"):
        model = f.relative_to(root).parts[0]
        s = json.loads(f.read_text()).get("n-samples", {})
        for t, v in s.items():
            ns[(model, t)] = v["effective"]
        mm = sum(v["effective"] for t, v in s.items() if t.startswith("mmlu_"))
        if mm:
            ns[(model, "mmlu")] = mm
    for t, metric, _, _ in TASKS:
        for _, r in df[(df.task == t) & (df.metric == metric)].iterrows():
            out[(r.model, t)] = (r.value, ns[(r.model, t)])
    return out


se = lambda p, n: math.sqrt(p * (1 - p) / n)

# ---------------------------------------------------------------- Figure 1: small models
B = bench(ROOT / "benchmarks" / "hw3_base")
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [3.3, 1]})
w = 0.8 / len(MODELS)
for i, (m, col) in enumerate(MODELS):
    xs, ys, es = [], [], []
    for j, (t, _, _, _) in enumerate(TASKS):
        if (m, t) in B:
            p, n = B[(m, t)]
            xs.append(j - 0.4 + w * (i + 0.5)); ys.append(100 * p); es.append(100 * se(p, n))
    a.bar(xs, ys, w * 0.92, color=col, label=m, yerr=es, capsize=2, error_kw={"lw": 0.8, "ecolor": "#333"})
for j, (_, _, chance, _) in enumerate(TASKS):
    a.hlines(100 * chance, j - 0.45, j + 0.45, colors="#222", linestyles="--", lw=1.1,
             label="chance" if j == 0 else None)
a.set_xticks(range(len(TASKS)), [lab for *_, lab in TASKS])
a.set_ylabel("accuracy (%)  ± 1 SE")
a.set_title("Benchmarks (lm-eval, 0-shot log-likelihood; GSM8K 5-shot generated)")
a.legend(ncol=5, loc="upper right", fontsize=8)
a.set_ylim(0, 85)
a.grid(axis="x", visible=False)
bp = []
for m, col in MODELS:
    f = ROOT / "bpb" / m / "metrics.json"
    if f.exists():
        bp.append((m, json.loads(f.read_text())["val_bpb"], col))
b.barh([x[0].replace("-Base", "") for x in bp][::-1], [x[1] for x in bp][::-1], color=[x[2] for x in bp][::-1], height=0.6)
for k, (_, v, _) in enumerate(bp[::-1]):
    b.text(v + 0.003, k, f"{v:.3f}", va="center", fontsize=8.5)
b.set_xlim(0.85, 1.05)
b.set_xlabel("bits per byte (lower is better)")
b.set_title("FineWeb val bpb")
b.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "fig1_small_models.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: SFT
RANKS = [("r4", "r = 4", YELLOW), ("r16", "r = 16", BLUE), ("r64", "r = 64", VIOLET)]
runs = {}
for d in sorted((ROOT / "sft").glob("r*_s*")):
    if (d / "metrics.json").exists():
        m = json.loads((d / "metrics.json").read_text())
        c = [json.loads(l) for l in (d / "eval_log.jsonl").read_text().splitlines() if l.strip()]
        runs.setdefault(d.name.split("_")[0], []).append((m, c))
T = bench(ROOT / "benchmarks" / "hw3_sft")
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
for key, lab, col in RANKS:
    if key not in runs:
        continue
    rs = runs[key]
    x = np.array([0] + [e["step"] for e in rs[0][1]]) * 16
    y = np.array([[m["before_val_response_nll"]] + [e["val_response_nll"] for e in c] for m, c in rs])
    a.plot(x, y.mean(0), "-o", color=col, label=f"{lab} ({len(rs)} seeds)")
    a.fill_between(x, y.min(0), y.max(0), color=col, alpha=0.18, lw=0)
a.set_xlabel("training examples seen (250 steps × 16)")
a.set_ylabel("held-out answer loss (nats / token)")
a.set_title("SFT on 2,000 Alpaca examples, SmolLM2-135M + LoRA")
a.legend()
# alignment tax: SFT minus base, points
if T and B:
    w = 0.8 / len(RANKS)
    for i, (key, lab, col) in enumerate(RANKS):
        xs, ys, es, dots = [], [], [], []
        for j, (t, _, _, _) in enumerate(TASKS):
            seeds = [v for (mm, tt), v in T.items() if tt == t and mm.startswith(f"SFT-{key}-")]
            if not seeds or ("SmolLM2-135M", t) not in B:
                continue
            p0, n = B[("SmolLM2-135M", t)]
            d = [100 * (p - p0) for p, _ in seeds]
            xs.append(j - 0.4 + w * (i + 0.5)); ys.append(np.mean(d))
            es.append(100 * math.sqrt(2) * se(p0, n))     # SE of a difference of two accuracies on the same n
            dots.append(d)
        b.bar(xs, ys, w * 0.92, color=col, label=lab, yerr=es, capsize=2, error_kw={"lw": 0.8, "ecolor": "#333"})
        for x0, d in zip(xs, dots):
            b.plot([x0] * len(d), d, "o", color="#222", ms=2.5)
    b.axhline(0, color="#222", lw=0.9)
    b.set_xticks(range(len(TASKS)), [lab for *_, lab in TASKS])
    b.set_ylabel("SFT − base (accuracy points)")
    b.set_title("Alignment tax: bars = mean of 2 seeds, dots = seeds, ±√2·SE")
    b.legend(ncol=3, loc="lower left")
    b.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(OUT / "fig2_sft.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: DPO
D = {}
for d in sorted((ROOT / "dpo").glob("b*_s*")):
    if (d / "metrics.json").exists():
        m = json.loads((d / "metrics.json").read_text())
        m["curve"] = [json.loads(l) for l in (d / "eval_log.jsonl").read_text().splitlines() if l.strip()]
        D.setdefault(float(d.name.split("_")[0][1:]), []).append(m)
if D:
    betas = sorted(D)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, key, lab in [(axs[0], "after_val_reward_acc", "held-out reward accuracy"),
                         (axs[1], "after_val_reward_margin", "held-out reward margin  β·Δ log-ratio")]:
        mean = [np.mean([m[key] for m in D[bt]]) for bt in betas]
        ax.plot(range(len(betas)), mean, "-", color=BLUE)
        for k, bt in enumerate(betas):
            ax.plot([k] * len(D[bt]), [m[key] for m in D[bt]], "o", color=BLUE, ms=5, alpha=0.75)
        ax.set_xticks(range(len(betas)), [f"β = {bt:g}" for bt in betas])
        ax.set_ylabel(lab)
    axs[0].axhline(0.5, color="#222", ls="--", lw=1.1, label="chance / before DPO")
    axs[0].axhspan(0.5 - 2 * 0.05, 0.5 + 2 * 0.05, color=GREY, alpha=0.15, lw=0, label="±2 SE at n = 100")
    axs[0].set_ylim(0.35, 0.85)
    axs[0].legend(loc="upper left")
    axs[0].set_title("Reward accuracy (dots = seeds)")
    ax2 = axs[1].twinx()
    ax2.spines["right"].set_visible(True)
    lr = [np.mean([m["after_val_reward_margin"] / bt for m in D[bt]]) for bt in betas]
    ax2.plot(range(len(betas)), lr, "--s", color=ORANGE, ms=4)
    ax2.set_ylabel("Δ log-ratio = margin / β", color=ORANGE)
    ax2.grid(False)
    axs[1].set_title("Margin (blue) and raw log-ratio (orange)")
    cols = {0.05: YELLOW, 0.1: BLUE, 0.5: VIOLET}
    for bt in betas:
        for m in D[bt]:
            if len(m["curve"]) > 1:              # seed 1337 has a mid-run evaluation at step 50
                x = [0] + [e["step"] for e in m["curve"]]
                y = [m["before_val_reward_acc"]] + [e["val_reward_acc"] for e in m["curve"]]
                axs[2].plot(x, y, "-o", color=cols.get(bt, GREY), label=f"β = {bt:g}")
    axs[2].axhline(0.5, color="#222", ls="--", lw=1.1)
    axs[2].set_xlabel("DPO step (8 pairs / step)")
    axs[2].set_ylabel("held-out reward accuracy")
    axs[2].set_title("During training (seed 1337)")
    axs[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig3_dpo.png")
    plt.close(fig)

# ---------------------------------------------------------------- Figure 4: architecture
A = json.loads((ROOT / "arch" / "arch.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
comps = [("embedding", "embedding (tied)", GREY), ("full attention", "full attention", RED),
         ("linear attention (Gated DeltaNet)", "Gated DeltaNet", AQUA), ("MLP", "MLP", BLUE)]
names = list(A)[::-1]
left = np.zeros(len(names))
for key, lab, col in comps:
    v = np.array([A[m]["params_by_component"].get(key, 0) / 1e6 for m in names])
    a.barh([m.split("/")[1] for m in names], v, left=left, color=col, label=lab, height=0.6)
    left += v
a.set_xlabel("parameters (millions; language model only, no MTP / vision)")
a.set_title("Parameters per component")
a.legend(ncol=2, loc="lower right")
a.grid(axis="y", visible=False)
T_ = np.array([2 ** k for k in range(10, 19)])
for m, lab, col, ls in [("Qwen/Qwen3.5-2B", "Qwen3.5-2B (6 full + 18 DeltaNet)", AQUA, "-"),
                        ("Qwen/Qwen3-1.7B", "Qwen3-1.7B (28 full, 8 KV heads)", RED, "-")]:
    r = A[m]
    b.plot(T_, (r["kv_bytes_per_token"] * T_ + r["linear_state_bytes"]) / 1e9, ls, color=col, label=lab, marker="o")
r = A["Qwen/Qwen3.5-2B"]
b.plot(T_, r["kv_bytes_per_token_if_all_full"] * T_ / 1e9, "--", color=GREY, label="Qwen3.5-2B if all 24 layers were full")
for x in (32768, 262144):
    b.axvline(x, color="#222", lw=0.7, ls=":")
b.set_xscale("log", base=2)
b.set_yscale("log")
b.set_xticks([1024, 4096, 32768, 262144], ["1k", "4k", "32k", "262k"])
b.set_xlabel("context length (tokens)")
b.set_ylabel("cache per sequence (GB, bf16 KV)")
b.set_title("KV cache + recurrent state")
b.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig4_architecture.png")
plt.close(fig)
print("figures ->", OUT)
