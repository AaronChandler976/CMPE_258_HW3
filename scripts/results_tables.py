"""Every table in the HW3 report, generated from the run records.

    python scripts/results_tables.py outputs/hw3 results

Writes results/<part>/summary.csv + summary.md (seed statistics and paired tests use nanolm.analyze's own
summarize(); the run name is taken from the run directory, e.g. r16_s42 -> r16) and results/results_tables.md.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

from nanolm.analyze import load_runs, summarize
from nanolm.benchmarks import collect

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/hw3")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
OUT.mkdir(parents=True, exist_ok=True)
md = []

# primary metric per task (what lm_eval / the model cards report) and chance level
TASKS = [("arc_easy", "acc_norm", 0.25), ("arc_challenge", "acc_norm", 0.25), ("hellaswag", "acc_norm", 0.25),
         ("mmlu", "acc", 0.25), ("gsm8k", "exact_match_flexible-extract", 0.0)]
MODELS = ["SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B", "Qwen3-0.6B-Base"]


def n_questions(root: Path) -> dict:
    """(model, task) -> number of questions actually scored (MMLU: summed over its 57 subjects)."""
    n = {}
    for f in root.rglob("results_*.json"):
        model = f.relative_to(root).parts[0]
        ns = json.loads(f.read_text()).get("n-samples", {})
        for t, v in ns.items():
            n[(model, t)] = v["effective"]
        mm = sum(v["effective"] for t, v in ns.items() if t.startswith("mmlu_") and not t.endswith("_continuation"))
        if mm:
            n[(model, "mmlu")] = mm
    return n


def bench_table(root: Path) -> pd.DataFrame:
    if not root.exists():
        return pd.DataFrame()
    df = pd.DataFrame(collect(root))
    ns = n_questions(root)
    rows = []
    for (model, task), g in df.groupby(["model", "task"]):
        for t, metric, chance in TASKS:
            if t == task and metric in set(g.metric):
                p = float(g[g.metric == metric].value.iloc[0])
                n = ns.get((model, task))
                rows.append({"model": model, "task": task, "metric": metric, "acc": p, "n": n,
                             "se": math.sqrt(p * (1 - p) / n) if n else float("nan"), "chance": chance})
    return pd.DataFrame(rows)


def fmt(p, se):
    return f"{100 * p:.1f} ± {100 * se:.1f}"


# ------------------------------------------------------------------ task 1: bpb + benchmarks
bpb = []
for m in MODELS:
    f = ROOT / "bpb" / m / "metrics.json"
    if f.exists():
        r = json.loads(f.read_text())
        bpb.append({"model": m, "params_M": r["params"] / 1e6, "val_bpb": r["val_bpb"],
                    "bytes_per_token": r["bytes_per_token"], "eval_bytes": r["eval_bytes"], "eval_min": r["eval_time_sec"] / 60})
bpb = pd.DataFrame(bpb)
base = bench_table(ROOT / "benchmarks" / "hw3_base")
(OUT / "task1").mkdir(exist_ok=True)
bpb.to_csv(OUT / "task1" / "bpb.csv", index=False)
base.to_csv(OUT / "task1" / "benchmarks.csv", index=False)
md += ["## Table 1. Task 1: FineWeb bpb and benchmarks (accuracy % ± 1 SE, SE = sqrt(p(1-p)/n))", ""]
hdr = ["model", "params", "FineWeb bpb"] + [f"{t} ({'chance ' + str(int(100 * c)) if c else 'chance ~0'})" for t, _, c in TASKS]
md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for m in MODELS:
    b = bpb[bpb.model == m]
    cells = [m, f"{b.params_M.iloc[0]:.0f}M" if len(b) else "", f"{b.val_bpb.iloc[0]:.4f}" if len(b) else ""]
    for t, _, _ in TASKS:
        r = base[(base.model == m) & (base.task == t)] if len(base) else []
        cells.append(fmt(r.acc.iloc[0], r.se.iloc[0]) if len(r) else "")
    md.append("| " + " | ".join(cells) + " |")
if len(base):
    ns = base.groupby("task").n.first()
    md += ["", "Questions scored per task: " + ", ".join(f"{t} {int(ns[t])}" for t, _, _ in TASKS if t in ns), ""]

cz = bench_table(ROOT / "benchmarks" / "hw3_mmlu_cloze")
if len(cz) == 0 and (ROOT / "benchmarks" / "hw3_mmlu_cloze").exists():
    rows = []
    for r in collect(ROOT / "benchmarks" / "hw3_mmlu_cloze"):
        if r["task"] == "mmlu_continuation" and r["metric"] == "acc":
            rows.append({"model": r["model"], "acc": r["value"]})
    ns = n_questions(ROOT / "benchmarks" / "hw3_mmlu_cloze")
    cz = pd.DataFrame(rows)
    if len(cz):
        cz["n"] = [sum(v for (m, t), v in ns.items() if m == mm and t.endswith("_continuation")) for mm in cz.model]
        cz["se"] = (cz.acc * (1 - cz.acc) / cz.n) ** 0.5
if len(cz):
    cz.to_csv(OUT / "task1" / "mmlu_cloze.csv", index=False)
    md += ["## Table 1b. MMLU letter form (default lm_eval `mmlu`, all questions up to 300/subject) vs. cloze form (`mmlu_continuation`, 50/subject), 0-shot", "",
           "| model | letter form | cloze form |", "|---|---|---|"]
    for _, r in cz.iterrows():
        b = base[(base.model == r.model) & (base.task == "mmlu")]
        md.append(f"| {r.model} | {fmt(b.acc.iloc[0], b.se.iloc[0]) if len(b) else ''} | {fmt(r.acc, r.se)} (n = {int(r.n)}) |")
    md.append("")

# ------------------------------------------------------------------ task 2: scoring rule
nf = ROOT / "crosscheck" / "norm_flip_smollm2_360m.json"
if nf.exists():
    r = json.loads(nf.read_text())
    ours = (ROOT / "crosscheck" / "ours_smollm2_360m.txt").read_text().strip()
    md += ["## Table 2. Task 2: scoring rule on ARC-Easy, SmolLM2-360M, first 300 test questions", "",
           f"- ours: `{ours}`",
           f"- recomputed from lm_eval's logged log-likelihoods: acc {r['acc']:.4f}, acc_norm (chars, lm_eval rule) {r['acc_norm_char']:.4f}, "
           f"acc_norm (chars incl. leading space) {r['acc_norm_char_with_space']:.4f}, acc_norm (tokens) {r['acc_norm_token']:.4f}",
           f"- char -> token normalization changes {r['flip_char_to_token']} of {r['n']} predictions: "
           f"{r['flip_fixed']} wrong -> right, {r['flip_broken']} right -> wrong, "
           f"{r['flip_char_to_token'] - r['flip_fixed'] - r['flip_broken']} wrong -> a different wrong answer", ""]

# ------------------------------------------------------------------ task 3: SFT
sft = load_runs([str(ROOT / "sft")])
if len(sft):
    sft["name"] = sft.run_dir.map(lambda d: Path(d).name.split("_")[0])
    sft["delta_nll"] = sft.after_val_response_nll - sft.before_val_response_nll
    sft["lora_pct"] = 100 * sft.trainable_params / sft.params
    (OUT / "task3").mkdir(exist_ok=True)
    sft.drop(columns=["run_dir"]).assign(run=sft.run_dir.map(lambda d: Path(d).name)).to_csv(OUT / "task3" / "summary.csv", index=False)
    s = summarize(sft, "after_val_response_nll", "r16")
    s["trainable_M"] = sft.groupby("name").trainable_params.first() / 1e6
    s = s.loc[[k for k in ["r4", "r16", "r64"] if k in s.index]]
    (OUT / "task3" / "summary.md").write_text(s.to_markdown(floatfmt=".4f"))
    md += ["## Table 3. Task 3: SFT, held-out answer loss (nats/token), SmolLM2-135M, mean ± std over 2 seeds", "",
           f"Before SFT: {sft.before_val_response_nll.iloc[0]:.4f} (perplexity {math.exp(sft.before_val_response_nll.iloc[0]):.2f}).", "",
           "| LoRA rank | trainable params | after SFT | perplexity | Δ vs r=16 | paired p | train min |", "|---|---|---|---|---|---|---|"]
    for k, r in s.iterrows():
        md.append(f"| {k[1:]} | {r.trainable_M:.2f}M ({100 * r.trainable_M * 1e6 / r.params_M / 1e6:.2f}%) | "
                  f"{r.after_val_response_nll_mean:.4f} ± {r.after_val_response_nll_std:.5f} | {math.exp(r.after_val_response_nll_mean):.2f} | "
                  f"{r.delta_vs_r16:+.4f} | {'' if pd.isna(r.paired_p) else f'{r.paired_p:.3f}'} | {r.train_min:.0f} |")
    md.append("")

# alignment tax
tax = bench_table(ROOT / "benchmarks" / "hw3_sft")
if len(tax) and len(base):
    tax["rank"] = tax.model.str.extract(r"SFT-(r\d+)-")[0]
    b0 = base[base.model == "SmolLM2-135M"].set_index("task")
    tax.to_csv(OUT / "task3" / "alignment_tax.csv", index=False)
    md += ["## Table 4. Task 3: alignment tax, SmolLM2-135M before vs. after SFT (accuracy %, after = mean of 2 seeds; Δ in points)", "",
           "| task | base ± SE | r=4 | r=16 | r=64 |", "|---|---|---|---|---|"]
    for t, _, _ in TASKS:
        if t not in b0.index:
            continue
        cells = [t, fmt(b0.loc[t, "acc"], b0.loc[t, "se"])]
        for rk in ["r4", "r16", "r64"]:
            g = tax[(tax.task == t) & (tax["rank"] == rk)]
            cells.append(f"{100 * g.acc.mean():.1f} ({100 * (g.acc.mean() - b0.loc[t, 'acc']):+.1f}; seeds {', '.join(f'{100 * a:.1f}' for a in g.acc)})" if len(g) else "")
        md.append("| " + " | ".join(cells) + " |")
    md.append("")

# ------------------------------------------------------------------ task 4: DPO
dpo = load_runs([str(ROOT / "dpo")])
if len(dpo):
    dpo["name"] = dpo.run_dir.map(lambda d: Path(d).name.split("_")[0])
    dpo["beta"] = dpo.name.str[1:].astype(float)
    dpo["logratio_margin"] = dpo.after_val_reward_margin / dpo.beta
    (OUT / "task4").mkdir(exist_ok=True)
    dpo.drop(columns=["run_dir"]).assign(run=dpo.run_dir.map(lambda d: Path(d).name)).to_csv(OUT / "task4" / "summary.csv", index=False)
    (OUT / "task4" / "summary.md").write_text("\n\n".join(
        f"### {m}\n\n" + summarize(dpo, m, "b0.1").drop(columns=["params_M"]).to_markdown(floatfmt=".4f")
        for m in ["after_val_reward_acc", "after_val_reward_margin", "logratio_margin", "after_val_policy_prefers_chosen"]))
    g = dpo.groupby("beta")
    md += ["## Table 5. Task 4: DPO on Qwen2.5-0.5B-Instruct, 100 held-out UltraFeedback pairs (mean ± std over seeds)", "",
           f"Before DPO: reward accuracy 0.50 (all ties), margin 0, policy prefers chosen {dpo.before_val_policy_prefers_chosen.iloc[0]:.2f}.", "",
           "| β | seeds | reward accuracy | reward margin β·Δlogratio | Δlogratio (margin/β) | policy prefers chosen | train min |",
           "|---|---|---|---|---|---|---|"]
    for b, x in g:
        sd = lambda c: f"{x[c].mean():.3f} ± {x[c].std(ddof=1):.3f}" if len(x) > 1 else f"{x[c].mean():.3f}"
        md.append(f"| {b:g} | {len(x)} | {sd('after_val_reward_acc')} | {sd('after_val_reward_margin')} | {sd('logratio_margin')} | "
                  f"{sd('after_val_policy_prefers_chosen')} | {x.train_time_sec.mean() / 60:.0f} |")
    md.append("")

# ------------------------------------------------------------------ task 5: architecture
af = ROOT / "arch" / "arch.json"
if af.exists():
    A = json.loads(af.read_text())
    comps = ["embedding", "full attention", "linear attention (Gated DeltaNet)", "MLP", "norms"]
    md += ["## Table 6. Task 5: parameters per component (millions, % of the language model) and cache size", "",
           "| model | layers (linear/full) | KV heads × dim | " + " | ".join(comps) + " | total | KV/token | cache @32k | cache @262k |",
           "|" + "---|" * (len(comps) + 7)]
    for m, r in A.items():
        pc = r["params_by_component"]
        cells = [m.split("/")[1], f"{r['layers']} ({r['linear_attention_layers']}/{r['full_attention_layers']})",
                 f"{r['kv_heads']} × {r['head_dim']}"]
        cells += [f"{pc.get(c, 0) / 1e6:.1f} ({100 * pc.get(c, 0) / r['total_params']:.0f}%)" if pc.get(c) else "—" for c in comps]
        cells += [f"{r['total_params'] / 1e6:.0f}M", f"{r['kv_bytes_per_token'] / 1024:.0f} KiB",
                  f"{r['cache_GB']['32768']:.2f} GB", f"{r['cache_GB']['262144']:.2f} GB"]
        md.append("| " + " | ".join(cells) + " |")
    md.append("")

(OUT / "results_tables.md").write_text("\n".join(md))
print("\n".join(md))
