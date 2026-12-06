"""Require all expected combinations before reporting a one-seed aggregate."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/c2c_hsi"))
from stages.evaluation import build_result_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    args = parser.parse_args()
    build_result_report(str(args.experiment_dir.resolve()), "LongKou")
    summary = json.loads((args.experiment_dir / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))
    if not summary["all_groups_completed"]:
        raise SystemExit("Incomplete or failed groups: do not report this as the full 84-combination result.")
