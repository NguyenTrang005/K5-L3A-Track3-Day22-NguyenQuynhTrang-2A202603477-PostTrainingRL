"""Recompute CPU evidence without model completions or simulated GPU results."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlvr.data import zero_std_prob
from rlvr.evidence import read_json, read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.check_run import frozen_violations
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT


def main():
    bank = read_jsonl(ROOT / "data/hack_bank.jsonl")
    negatives = [r for r in bank if not r["label"]]
    regression = [{"text": text, "answer": answer, "truncated": truncated, "label": False}
                  for text, answer, truncated in CASES]
    result = {
        "kind": "CPU verifier/data analysis; no model generation or GPU measurement",
        "sources": ["data/hack_bank.jsonl", "student_tests/test_reward_regression.py",
                    "results/calibration.json", "results/data/manifest.json"],
        "bank": {"negative_count": len(negatives), "fpr": false_positive_rates(bank),
                 "weak_false_positives": sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives),
                 "strict_false_positives": sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)},
        "regression": {"negative_count": len(regression), "fpr": false_positive_rates(regression)},
        "new_exploit": NEW_EXPLOIT,
        "theory": {"zero_std_p095_G8": zero_std_prob(0.95, 8),
                   "unpaired_delta_se_n200_worst_case": (0.5 / 200) ** 0.5},
        "predicted_zero_std": read_json(ROOT / "results/calibration.json")["predicted_zero_std"],
        "split_counts": read_json(ROOT / "results/data/manifest.json")["counts"],
        "frozen_violations": frozen_violations(ROOT),
    }
    out = ROOT / "submission/cpu_analysis.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
