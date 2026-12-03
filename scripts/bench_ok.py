"""Exit 1 unless every (model, group) job of a benchmark config finished (nanolm.benchmarks run exits 0 even on FAIL)."""
import sys
from nanolm.benchmarks import load_bench_config, jobs_for
missing = [f"{j['model']}/{j['group']}" for j in jobs_for(load_bench_config(sys.argv[1])) if not (j["dir"] / "DONE").exists()]
print("missing:", missing) if missing else None
sys.exit(1 if missing else 0)
