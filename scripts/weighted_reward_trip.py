"""Parameterized TRIP GRPO reward function for reward-coefficient sensitivity experiments."""
import math

from verl_reward_trip import compute_score as original_score


def compute_score(
    data_source=None,
    solution_str="",
    ground_truth="",
    extra_info=None,
    answer_weight=1.0,
    format_weight=0.1,
    conflict_weight=0.5,
    state_weight=0.5,
    mode="tiered",
    **kwargs,
):
    weights = tuple(float(x) for x in (answer_weight, format_weight, conflict_weight, state_weight))
    if any(not math.isfinite(x) or x < 0 for x in weights):
        raise ValueError("Reward weights must be finite and nonnegative")
    if mode != "tiered":
        raise ValueError("Weighted reward requires mode='tiered' (full output schema)")
    result = original_score(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        mode="tiered",
    )
    a, f, c, v = weights
    result["score"] = (
        a * result["accuracy"]
        + f * result["format_ok"]
        + c * result["consistency"]
        + v * result["verif_strict"]
    )
    return result
