"""TRIP rewards used by verl. The first three modes form the main comparison.

reward_kwargs.mode:
  answer        +1 if "plausible" is right, +0.1 if the JSON is well-formed (format only, content unchecked)
  answer_conflict answer reward, plus +0.5 for the correct choice AND conflict sentence pair
  tiered        answer reward, plus +0.5 for the right conflict pair and +0.5 for a strictly matching state
  answer_nofmt  +1 if "plausible" is right; no format bonus (earlier diagnostic)
  rf_answer     explanation-first JSON: 1 if "plausible" is right AND the JSON is complete
  rf_locate     reasoning-first JSON: 1 if "plausible" AND the break sentence j are right,
                AND the JSON is complete (earlier diagnostic)
The rf_* modes expect prompts built with mode="rf" (data/rl_rf). They require
complete JSON before awarding an answer reward; format alone earns nothing.
Always returns the same metric keys so validation logs accuracy / consistency / verifiability / j / i / self-consistency.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trip_common import (extract_json, normalize_rf, rf_extras, score, split_thinking,  # noqa: E402
                         well_formed, well_formed_rf)


def compute_score(data_source=None, solution_str="", ground_truth="", extra_info=None, mode="answer", **kwargs):
    """Score one generated answer and return reward plus evaluation metrics.

    C and V already require the earlier checks to pass. A correct conflict pair
    earns no conflict bonus if the model chose the wrong story. The 0.1 format
    bonus checks structure only, not whether the explanation is true.
    """
    out = dict(score=0.0, accuracy=0.0, consistency=0.0, verif_lenient=0.0, verif_strict=0.0, format_ok=0.0,
               parse_ok=0.0, resp_chars=0.0, j_right=0.0, i_right=0.0, self_consistent=0.0)
    try:
        rf = mode.startswith("rf_")
        text = solution_str if isinstance(solution_str, str) else str(solution_str or "")
        out["resp_chars"] = float(len(text))
        gold = json.loads(extra_info["gold"])
        ex = dict(confl_pairs=[tuple(p) for p in gold["confl_pairs"]], gold_states=gold["gold_states"])
        raw = extract_json(split_thinking(text)[1])
        obj = normalize_rf(raw) if rf else raw
        item = {"gold_letter": gold["gold_letter"]}
        r = score(item, ex, obj)
        r.update(rf_extras(item, ex, obj))
        for k in ("accuracy", "consistency", "verif_lenient", "verif_strict", "j_right", "i_right", "self_consistent"):
            out[k] = float(r[k])
        out["parse_ok"] = float(raw is not None)
        out["format_ok"] = float(well_formed_rf(raw) if rf else well_formed(raw))
        if mode == "answer":
            s = out["accuracy"] + 0.1 * out["format_ok"]
        elif mode == "answer_conflict":
            s = out["accuracy"] + 0.1 * out["format_ok"] + 0.5 * out["consistency"]
        elif mode == "tiered":
            s = out["accuracy"] + 0.1 * out["format_ok"] + 0.5 * out["consistency"] + 0.5 * out["verif_strict"]
        elif mode == "answer_nofmt":
            s = out["accuracy"]
        elif mode == "rf_answer":
            s = out["accuracy"] * out["format_ok"]
        elif mode == "rf_locate":
            s = out["accuracy"] * out["j_right"] * out["format_ok"]
        else:
            raise ValueError(f"unknown reward mode {mode}")
        out["score"] = s
    except Exception as e:  # never raise inside the trainer
        print(f"[trip reward] {type(e).__name__}: {e}", file=sys.stderr)
    return out
