"""Simple counts over the 5 greedy samples (128 new tokens each) written before/after SFT and DPO.

    python scripts/sample_stats.py outputs/hw3 results/sample_stats.csv
"""
import csv, re, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])


def answers(path):
    parts = re.split(r"^### (.+)$", path.read_text(), flags=re.M)[1:]
    # the SFT "before" text itself contains '### Instruction:' lines; keep only the 5 eval prompts
    return [(parts[i].strip(), parts[i + 1].strip()) for i in range(0, len(parts), 2)]


PROMPTS = ["Give three tips", "Explain what a language model", "Write a haiku", "What is the capital", "Translate 'good morning'"]
rows = []
for kind in ("sft", "dpo"):
    for d in sorted((root / kind).glob("*_s*")):
        for when in ("before", "after"):
            f = d / f"samples_{when}.txt"
            if not f.exists():
                continue
            text = f.read_text()
            blocks = re.split(r"^### (?=" + "|".join(re.escape(p) for p in PROMPTS) + ")", text, flags=re.M)[1:]
            words = [len(b.split("\n", 1)[1].split()) if "\n" in b else 0 for b in blocks]
            rows.append({
                "run": f"{kind}/{d.name}", "when": when, "n_prompts": len(blocks),
                "mean_words": round(sum(words) / max(len(words), 1), 1),
                "echoes_template": sum(("### Instruction" in b or "### Response" in b) for b in blocks),
                "repeated_lines": sum(len(l := [x for x in b.split("\n")[1:] if x.strip()]) - len(set(l)) > 0 for b in blocks),
                "starts_certainly": sum(b.split("\n", 1)[1].strip().startswith("Certainly") for b in blocks if "\n" in b),
                "markdown_bold": text.count("**") // 2,
                "pinyin_given": "; ".join(re.findall(r"早上好[!！]?\"?\s*\(([^)]*)\)", text)),   # correct: zǎo shang hǎo
            })
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
