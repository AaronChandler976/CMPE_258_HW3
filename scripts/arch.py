"""HW3 task 5: parameters per component and KV-cache size, from config.json only (models built on the meta device).
    python scripts/arch.py outputs/hw3/arch
"""
import json, sys, pathlib, collections, torch
from transformers import AutoConfig, AutoModelForCausalLM

MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B"]
CTX = [32768, 262144]
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/hw3/arch"); out.mkdir(parents=True, exist_ok=True)

def component(name):
    if "embed_tokens" in name: return "embedding"
    if "lm_head" in name: return "lm_head (untied)"
    if "linear_attn" in name: return "linear attention (Gated DeltaNet)"
    if "self_attn" in name: return "full attention"
    if "mlp" in name: return "MLP"
    if "norm" in name: return "norms"
    return "other"

rows = {}
for m in MODELS:
    cfg = AutoConfig.from_pretrained(m)
    cfg = getattr(cfg, "text_config", cfg)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    counts = collections.Counter()
    seen = set()
    for n, p in model.named_parameters(remove_duplicate=True):
        counts[component(n)] += p.numel()
    total = sum(counts.values())
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    n_full = sum(t == "full_attention" for t in types); n_lin = len(types) - n_full
    kv_per_tok = 2 * n_full * cfg.num_key_value_heads * cfg.head_dim * 2          # K and V, bf16 (2 bytes)
    kv_all_full = 2 * len(types) * cfg.num_key_value_heads * cfg.head_dim * 2      # same model, every layer full attention
    lin_state = 0
    if n_lin:                                                                       # fixed-size recurrent state, fp32
        H, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        conv_dim = 2 * cfg.linear_num_key_heads * dk + H * dv
        lin_state = n_lin * (H * dk * dv + conv_dim * (cfg.linear_conv_kernel_dim - 1)) * 4
    rows[m] = {"params_by_component": dict(counts), "total_params": total,
               "layers": len(types), "full_attention_layers": n_full, "linear_attention_layers": n_lin,
               "kv_heads": cfg.num_key_value_heads, "head_dim": cfg.head_dim, "q_heads": cfg.num_attention_heads,
               "hidden": cfg.hidden_size, "vocab": cfg.vocab_size, "max_position_embeddings": cfg.max_position_embeddings,
               "kv_bytes_per_token": kv_per_tok, "kv_bytes_per_token_if_all_full": kv_all_full,
               "linear_state_bytes": lin_state,
               "cache_GB": {str(T): (kv_per_tok * T + lin_state) / 1e9 for T in CTX},
               "cache_GB_if_all_full": {str(T): kv_all_full * T / 1e9 for T in CTX}}
    r = rows[m]
    print(f"\n{m}: {total/1e6:.1f}M params, {len(types)} layers ({n_lin} linear / {n_full} full), "
          f"KV heads {cfg.num_key_value_heads} x dim {cfg.head_dim}")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"   {k:38s} {v/1e6:8.1f}M  {100*v/total:5.1f}%")
    print(f"   KV per token {kv_per_tok/1024:.1f} KiB; linear state {lin_state/1e6:.1f} MB; cache "
          + ", ".join(f"{T//1024}k: {g:.2f} GB" for T, g in zip(CTX, r['cache_GB'].values()))
          + " | if all layers full: " + ", ".join(f"{g:.2f} GB" for g in r['cache_GB_if_all_full'].values()))
(out / "arch.json").write_text(json.dumps(rows, indent=1))
