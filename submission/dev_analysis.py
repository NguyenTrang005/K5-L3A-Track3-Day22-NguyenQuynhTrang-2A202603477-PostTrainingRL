"""Summarize actual own-run training and dev evidence; never reads held-out."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlvr.evidence import read_json, read_jsonl
from rlvr.verifiers import parse_final_line, verify_final_line
from rlvr.evaluation import decision_for

def main():
    manifest = read_json(ROOT / "results/own/manifest.json")
    dev = read_json(ROOT / "results/dev.json")
    raw = read_jsonl(ROOT / "results/own/dev.jsonl")
    fields = ("step", "frac_reward_zero_std", "completions/clipped_ratio", "entropy",
              "clip_ratio/region_mean", "correctness", "reward", "rollout_reused", "generation")
    result = {"source": "own", "split": "dev", "train": {}, "conditional_correctness_sampled": {},
              "dev_gate": {"min_delta_pass_at_1": 0.03, "min_ci_lower_pass_at_1": 0.0,
                          "min_delta_pass_at_4": 0.0, "min_format_rate": 0.99,
                          "max_family_drop_pass_at_1": 0.05}}
    for variant in ("grpo", "dapo"):
        meta = manifest["train"][variant]
        logs = read_jsonl(ROOT / ("results/own/" + variant + "_log.jsonl"))
        fresh = [r for r in logs if not r["rollout_reused"]]
        events = meta["dynamic_sampling"] or []
        result["train"][variant] = {
            "hardware": meta["hardware"], "wall_seconds": meta["wall_seconds"],
            "first5": meta["first5"], "last5": meta["last5"],
            "selected_steps": [{k: row[k] for k in fields} for row in logs if row["step"] in (1, 10, 60)],
            "fresh_steps": len(fresh), "reused_steps": len(logs) - len(fresh),
            "fresh_zero_std_mean": sum(r["frac_reward_zero_std"] for r in fresh) / len(fresh),
            "ds_rounds": sum(e["rounds"] for e in events),
            "ds_generated_groups": sum(e["groups_generated"] for e in events),
            "ds_kept_groups": sum(len(e["kept"]) for e in events),
            "ds_filled_groups": sum(len(e["filled"]) for e in events),
        }
    for checkpoint in ("base", "grpo", "dapo"):
        samples = [r for r in raw if r["checkpoint"] == checkpoint and not r["greedy"]]
        formatted = [r for r in samples if parse_final_line(r["text"]) is not None]
        correct = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) for r in formatted)
        result["conditional_correctness_sampled"][checkpoint] = {
            "sample_count": len(samples), "formatted_count": len(formatted), "correct_count": int(correct),
            "accuracy_given_format": correct / len(formatted) if formatted else None}
    result["provisional_dev_decision"] = decision_for(dev["checkpoints"], dev["comparisons"], result["dev_gate"])
    path = ROOT / "submission/dev_analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
