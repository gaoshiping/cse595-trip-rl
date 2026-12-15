"""Reward-coefficient grid for the sensitivity analysis in Appendix E."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "experiments/reward_weights_protocol.json"
SEEDS = (1, 2)
STEPS = 50
CONFIGS = {
    "default": (1.0, 0.1, 0.5, 0.5),
    "explain_low": (1.0, 0.1, 0.25, 0.25),
    "explain_high": (1.0, 0.1, 1.0, 1.0),
    "conflict_heavy": (1.0, 0.1, 0.75, 0.25),
    "state_heavy": (1.0, 0.1, 0.25, 0.75),
    "no_format": (1.0, 0.0, 0.5, 0.5),
    "more_format": (1.0, 0.2, 0.5, 0.5),
}
KEYS = ("answer_weight", "format_weight", "conflict_weight", "state_weight")
