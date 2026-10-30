"""Convert TRIP train/dev pairs to verl's prompt and reward-data format."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trip_common import build_items  # noqa: E402
from trip_data import ROOT, load  # noqa: E402

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="full", choices=["full", "rf"],
                        help="full: main experiment; rf: earlier explanation-first diagnostic")
    args = parser.parse_args()

    import pandas as pd

    folder = "data/rl" if args.mode == "full" else "data/rl_rf"
    out_dir = os.path.join(ROOT, folder)
    os.makedirs(out_dir, exist_ok=True)
    for split in ("train", "dev"):
        examples = load(split)
        by_id = {example["example_id"]: example for example in examples}
        rows = []
        # Both A/B orders are included so always selecting A cannot solve the task.
        for index, item in enumerate(build_items(examples, args.mode)):
            example = by_id[item["example_id"]]
            gold = dict(gold_letter=item["gold_letter"],
                        confl_pairs=example["confl_pairs"], gold_states=example["gold_states"])
            # Gold labels are passed to the reward function, never shown in the prompt.
            rows.append(dict(
                data_source="trip",
                prompt=[{"role": "user", "content": item["prompt"]}],
                ability="physics",
                reward_model={"style": "rule", "ground_truth": item["gold_letter"]},
                extra_info={"index": index, "example_id": item["example_id"],
                            "swap": item["swap"], "split": split, "gold": json.dumps(gold)}))
        pd.DataFrame(rows).to_parquet(os.path.join(out_dir, f"{split}.parquet"))
        print(f"{split}: {len(rows)} prompts written to {out_dir}")


if __name__ == "__main__":
    main()
