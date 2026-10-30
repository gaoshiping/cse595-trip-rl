"""Summarize completed SFT evaluation and available answer-RL continuation curves.

Missing runs stay pending. This script never runs inference or touches test data.
"""
from pathlib import Path
import argparse
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "consistency", "verif_strict")


def val_summary(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 644:
        raise ValueError(f"Expected full dev generation, got {len(rows)} rows in {path}")
    return {"n": len(rows), **{k: sum(float(r[k]) for r in rows) / len(rows) for k in METRICS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/formal/sft_setup")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, trajectories = [], []
    for seed in (1, 2, 3):
        exp = f"formal_sft_s{seed}"
        path = ROOT / "results/formal/sft" / f"{exp}_full_dev.summary.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data["n"] != 644 or data["split"] != "dev":
                raise ValueError(f"Unexpected SFT evaluation: {path}")
            summaries.append({"method": "SFT", "seed": seed, "status": "complete", "source": str(path.relative_to(ROOT)),
                              **{k: data[k] for k in METRICS}, "n": data["n"]})
        else:
            summaries.append({"method": "SFT", "seed": seed, "status": "pending"})
        val_dir = ROOT / "outputs" / f"formal_sft_answer_s{seed}" / "val"
        for file in sorted(val_dir.glob("*.jsonl"), key=lambda f: int(f.stem)):
            # A file can exist while the trainer is still appending; wait for 644 rows.
            if len(file.read_text().splitlines()) != 644:
                continue
            trajectories.append({"seed": seed, "step": int(file.stem), **val_summary(file),
                                 "source": str(file.relative_to(ROOT))})
        final = next((r for r in trajectories if r["seed"] == seed and r["step"] == 200), None)
        summaries.append({"method": "SFT_then_answer_RL", "seed": seed,
                          "status": "complete" if final else "pending",
                          **({k: final[k] for k in (*METRICS, "n", "source")} if final else {})})
    report = {"evaluation": "original 322-pair development split, both A/B orders",
              "test_used": False, "scores": "joint A/C/V, denominator all 644 inputs",
              "summaries": summaries, "continuation_trajectories": trajectories,
              "comparison_note": "For retention, prefer the continuation's own step-0 and step-200 evaluation under the same engine."}
    (args.output_dir / "retention_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(args.output_dir / "retention_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "seed", "status", *METRICS, "n", "source"])
        writer.writeheader()
        writer.writerows(summaries)
    with open(args.output_dir / "retention_curves.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "step", "n", *METRICS, "source"])
        writer.writeheader()
        writer.writerows(trajectories)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
