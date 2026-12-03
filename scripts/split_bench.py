"""Split a benchmark config into one file per model (same name/out_dir, so results land in the same tree).
Only for chunking runs into < 2 h pieces; `python -m nanolm.benchmarks run -c <full config>` is equivalent."""
import sys, yaml, pathlib
cfg = yaml.safe_load(open(sys.argv[1])); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for m in cfg["models"]:
    c = dict(cfg, models=[m]); (out / f"{m['name']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
