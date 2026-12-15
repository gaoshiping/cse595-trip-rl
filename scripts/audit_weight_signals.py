"""Reweight saved training rollouts across alternative reward coefficients (Appendix E)."""
from collections import defaultdict
import hashlib
import json

import numpy as np

from analyze_clean_retention import context_for, write_csv
from trip_common import extract_json, score, split_thinking, well_formed
from weight_study_config import CONFIGS, PROTOCOL, ROOT


def normalized_advantage(reward):
    if np.std(reward, ddof=1) < 1e-12:
        return np.zeros_like(reward)
    return (reward - reward.mean()) / (reward.std(ddof=1) + 1e-6)


def main():
    protocol = json.loads((ROOT / PROTOCOL).read_text())
    plan = protocol["saved_rollout_diagnostic"]
    context = context_for("train")
    groups, proof = [], []
    outputs = malformed = ambiguous = 0

    for run in plan["runs"]:
        for step in plan["steps"]:
            path = ROOT / f"outputs/{run}/rollouts/{step}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing saved rollout file {path}. Precomputed output is in results/reward_weights/signal_audit.json."
                )
            raw = path.read_bytes()
            rows = [json.loads(s) for s in raw.splitlines() if s.strip()]
            assert len(rows) == 256, (run, step, len(rows))
            by_prompt = defaultdict(list)
            for r in rows:
                prompt = r["input"].removeprefix("user\n").removesuffix("\nassistant\n<think>\n\n</think>\n\n")
                item = context["prompts"][prompt]
                obj = extract_json(split_thinking(r["output"])[1])
                current = score(item, context["examples"][item["example_id"]], obj)
                assert r["gts"] == item["gold_letter"]
                assert all(current[k] == r[k] for k in ("accuracy", "consistency", "verif_strict"))
                f = float(well_formed(obj))
                assert f == r["format_ok"]
                values = [r["accuracy"], f, r["consistency"], r["verif_strict"]]
                assert abs(np.dot(values, CONFIGS["default"]) - r["score"]) < 1e-6
                by_prompt[r["input"]].append(values)
                outputs += 1
                malformed += int(f == 0)
            for values in by_prompt.values():
                if len(values) != 8:
                    ambiguous += 1
                else:
                    groups.append(np.asarray(values, dtype=float))
            proof.append(
                dict(
                    path=str(path.relative_to(ROOT)),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    rows=len(rows),
                )
            )

    stats = []
    for name, weights in CONFIGS.items():
        informative = unchanged = changed = zeroed = flipped = pairs = 0
        cosines = []
        for values in groups:
            baseline = values @ np.asarray(CONFIGS["default"])
            alternative = values @ np.asarray(weights)
            left = baseline[:, None] - baseline[None, :]
            right = alternative[:, None] - alternative[None, :]
            upper = np.triu(np.ones((8, 8), dtype=bool), 1)
            comparable = upper & (np.abs(left) > 1e-10)
            flipped += int(np.count_nonzero(comparable & (left * right < -1e-10)))
            pairs += int(np.count_nonzero(comparable))
            a, b = normalized_advantage(baseline), normalized_advantage(alternative)
            if np.linalg.norm(a) < 1e-10:
                continue
            informative += 1
            if np.linalg.norm(b) < 1e-10:
                zeroed += 1
                cosines.append(0.0)
                continue
            cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            cosines.append(cosine)
            if cosine >= 1 - 1e-8:
                unchanged += 1
            else:
                changed += 1
        stats.append(
            dict(
                config=name,
                weights=list(weights),
                groups=len(groups),
                informative_groups=informative,
                unchanged_direction_groups=unchanged,
                changed_direction_groups=changed,
                zeroed_groups=zeroed,
                mean_advantage_cosine=float(np.mean(cosines)),
                unchanged_direction_rate=unchanged / informative,
                strict_pair_rank_reversals=flipped,
                baseline_strict_pairs=pairs,
            )
        )

    out = ROOT / "results/reward_weights"
    out.mkdir(parents=True, exist_ok=True)
    constant_format = int(sum(np.ptp(g[:, 1]) == 0 for g in groups))
    two_levels = int(sum(len(np.unique(g @ np.asarray(CONFIGS["default"]))) == 2 for g in groups))
    summary = dict(
        status="complete",
        kind="fixed_samples_reward_signal_audit",
        outputs=outputs,
        malformed_outputs=malformed,
        groups=len(groups),
        ambiguous_prompt_groups_excluded=ambiguous,
        constant_format_groups=constant_format,
        two_reward_level_groups=two_levels,
        epsilon=1e-6,
        standard_deviation="sample SD, matching local verl GRPO implementation",
        scope=plan["note"],
        configurations=stats,
        source_files=proof,
    )
    (out / "signal_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(out / "signal_sensitivity.csv", stats)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("source_files", "configurations")}))


if __name__ == "__main__":
    main()
