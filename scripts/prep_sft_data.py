"""Build complete, annotation-grounded TRIP SFT targets (train/dev only).

Both physical values must be explicitly annotated at the two conflict sentences.
No default-state fallback, location-only target, unknown value, or test example is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from trip_common import build_items, score, well_formed
from trip_data import ADJ, CODE, ORIG, ROOT, head, load


def supported_candidates(ex, raw):
    """Keep states explicitly annotated at both conflicting sentences.

    The evaluation scorer can use default states for some examples; training
    targets deliberately require stronger evidence and never fill unknown values.
    """
    story = raw["stories"][1 - raw["label"]]
    candidates = []
    for i, j in sorted(ex["confl_pairs"]):
        for gold in ex["gold_states"][f"{i}-{j}"]["contra"]:
            att = gold["attribute"]
            if att not in ADJ or gold["after_i"] is None or gold["needed_by_j"] is None:
                continue
            left = [CODE[value][1] for entity, value in story["states"][i].get(att, [])
                    if head(entity) == head(gold["entity"]) and value in CODE]
            right = [CODE[value][0] for entity, value in story["states"][j].get(att, [])
                     if head(entity) == head(gold["entity"]) and value in CODE]
            after, needed = ADJ[att].index(gold["after_i"]), ADJ[att].index(gold["needed_by_j"])
            if after in left and needed in right and after != needed:
                candidates.append((i, j, gold))
    # Pick one valid explanation reproducibly when a story has several.
    return sorted(candidates, key=lambda c: (c[0], c[1], c[2]["attribute"], c[2]["entity"].lower(),
                                             c[2]["after_i"], c[2]["needed_by_j"]))


def encode_example(tokenizer, prompt, target, max_prompt_tokens=1024, max_length=1536):
    """Apply the inference chat template and supervise only the assistant answer."""
    messages = [{"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": target}],
                                         tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not full.startswith(prefix):
        raise ValueError("Completed chat does not begin with the generation prompt")
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat token boundary changed across prompt/completion")
    if len(prompt_ids) > max_prompt_tokens:
        raise ValueError("prompt_too_long")
    if len(ids) > max_length:
        raise ValueError("sequence_too_long")
    response = ids[len(prompt_ids):]
    if not response or tokenizer.eos_token_id not in response:
        raise ValueError("Response must contain content and the end-of-turn token")
    # -100 makes cross entropy ignore the story, instructions, and chat prefix.
    # The answer includes the end-of-turn token so the model also learns to stop.
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + response,
            "prompt_tokens": len(prompt_ids), "target_tokens": len(response)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--output-dir", type=Path, default=Path(ROOT) / "data/sft")
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    # Hugging Face honors HF_HUB_OFFLINE when a cached-only run is requested.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    raw_data = json.loads(Path(ORIG).read_text())[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "selection": "explicit_bilateral_conflicting_states",
              "target_selection": "lexicographic conflict pair, attribute, entity, values",
              "prompt_mode": "full", "both_story_orders": True, "test_used": False,
              "max_prompt_tokens": args.max_prompt_tokens, "max_length": args.max_length,
              "source_sha256": hashlib.sha256(Path(ORIG).read_bytes()).hexdigest(), "splits": {}}
    id_sets = {}
    # The held-out test split is not used to build or select SFT targets.
    for split in ("train", "dev"):
        examples = load(split)
        raw_by_id = {x["example_id"]: x for x in raw_data[split]}
        rows, rejected = [], []
        attributes = Counter()
        for ex in examples:
            candidates = supported_candidates(ex, raw_by_id[ex["example_id"]])
            if not candidates:
                rejected.append({"example_id": ex["example_id"], "reason": "no_complete_bilateral_conflict"})
                continue
            i, j, state = candidates[0]
            pair_rows = []
            try:
                for item in build_items([ex], "full"):
                    target_obj = {"plausible": item["gold_letter"], "conflict": [i + 1, j + 1], "state": state}
                    target = json.dumps(target_obj, ensure_ascii=False)
                    result = score(item, ex, target_obj)
                    assert well_formed(target_obj)
                    assert all(result[k] == 1 for k in ("accuracy", "consistency", "verif_strict"))
                    encoded = encode_example(tokenizer, item["prompt"], target,
                                             args.max_prompt_tokens, args.max_length)
                    pair_rows.append({**item, "split": split, "target": target, "target_obj": target_obj,
                                      "gold_source": "explicit_bilateral_annotations", **encoded})
            except ValueError as exc:
                rejected.append({"example_id": ex["example_id"], "reason": str(exc)})
                continue
            # Keep both display orders together, including when length checks fail.
            rows.extend(pair_rows)
            attributes[state["attribute"]] += 1
        path = args.output_dir / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        (args.output_dir / f"{split}_excluded.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rejected))
        id_sets[split] = {r["example_id"] for r in rows}
        report["splits"][split] = {"source_pairs": len(examples), "eligible_pairs": len(id_sets[split]),
                                   "rows": len(rows), "excluded_pairs": len(rejected),
                                   "exclusion_reasons": dict(Counter(r["reason"] for r in rejected)),
                                   "coverage": len(id_sets[split]) / len(examples),
                                   "attribute_pairs": dict(attributes), "all_targets_A_C_V_equal_one": True,
                                   "prompt_tokens_max": max(r["prompt_tokens"] for r in rows),
                                   "target_tokens_max": max(r["target_tokens"] for r in rows),
                                   "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if id_sets["train"] & id_sets["dev"]:
        raise ValueError("Train/dev example IDs overlap")
    (args.output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
