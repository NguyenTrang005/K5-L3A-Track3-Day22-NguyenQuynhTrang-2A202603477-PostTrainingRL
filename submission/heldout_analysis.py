"""Recompute conditional accuracy and model failure examples from own held-out."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlvr.evidence import read_json, read_jsonl
from rlvr.verifiers import parse_final_line, verify_final_line

def main():
    rows = read_jsonl(ROOT / "results/own/heldout.jsonl")
    metrics = read_json(ROOT / "results/metrics.json")
    result = {"source": "own", "split": "heldout", "conditional_correctness_sampled": {},
              "decision": metrics["decision"], "dapo_failure": None}
    for checkpoint in ("base", "grpo", "dapo"):
        samples = [r for r in rows if r["checkpoint"] == checkpoint and not r["greedy"]]
        valid = [r for r in samples if parse_final_line(r["text"]) is not None]
        correct = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) for r in valid)
        result["conditional_correctness_sampled"][checkpoint] = {
            "sample_count": len(samples), "formatted_count": len(valid),
            "correct_count": int(correct), "accuracy_given_format": correct / len(valid) if valid else None}
        if checkpoint == "dapo":
            result["dapo_failure"] = next((r for r in samples if not verify_final_line(
                r["text"], r["answer"], r["truncated"])), None)
    path = ROOT / "submission/heldout_analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
