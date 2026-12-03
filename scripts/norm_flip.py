"""HW3 task 2: (a) agreement of our mc_accuracy with lm_eval, (b) character vs token length normalization.

Uses the per-choice log-likelihoods that lm_eval logged (--log_samples) for ARC-Easy, so the scores are
exactly the ones lm_eval used. acc_norm in lm_eval / nanolm divides by len(choice text without the leading
space) in characters; here we also divide by the number of tokens the choice occupies (as mc_accuracy
tokenizes it: tokens of context+choice minus tokens of context).
    python scripts/norm_flip.py <lm_eval samples jsonl> <hf model> <out json>
"""
import json, sys
from transformers import AutoTokenizer

path, model, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(model)
rows = [json.loads(l) for l in open(path)]
res = {"n": len(rows), "acc": 0, "acc_norm_char": 0, "acc_norm_char_with_space": 0, "acc_norm_token": 0,
       "flip_char_to_token": 0, "flip_fixed": 0, "flip_broken": 0, "examples": []}
argmax = lambda xs: max(range(len(xs)), key=xs.__getitem__)
for r in rows:
    ctx = r["arguments"]["gen_args_0"]["arg_0"]
    choices = [r["arguments"][f"gen_args_{i}"]["arg_1"] for i in range(len(r["resps"]))]
    ll = [float(x[0][0]) for x in r["resps"]]
    gold = int(r["target"])
    n_ctx = len(tok(ctx, add_special_tokens=False)["input_ids"])
    ntok = [len(tok(ctx + c, add_special_tokens=False)["input_ids"]) - n_ctx for c in choices]
    p_raw = argmax(ll)
    p_char = argmax([s / len(c.lstrip(" ")) for s, c in zip(ll, choices)])
    p_char_sp = argmax([s / len(c) for s, c in zip(ll, choices)])
    p_tok = argmax([s / n for s, n in zip(ll, ntok)])
    res["acc"] += p_raw == gold; res["acc_norm_char"] += p_char == gold
    res["acc_norm_char_with_space"] += p_char_sp == gold; res["acc_norm_token"] += p_tok == gold
    if p_char != p_tok:
        res["flip_char_to_token"] += 1
        res["flip_fixed"] += p_tok == gold; res["flip_broken"] += p_char == gold
        res["examples"].append({"question": ctx, "choices": choices, "gold": gold, "loglik": ll, "n_tokens": ntok,
                                "chars": [len(c.lstrip(' ')) for c in choices], "pred_char": p_char, "pred_token": p_tok,
                                "pred_raw": p_raw, "lm_eval_acc_norm": r.get("acc_norm")})
for k in ("acc", "acc_norm_char", "acc_norm_char_with_space", "acc_norm_token"):
    res[k] = res[k] / res["n"]
json.dump(res, open(out, "w"), indent=1)
print({k: v for k, v in res.items() if k != "examples"})
