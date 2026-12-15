"""Evaluate inference-only baselines (4-shot and Qwen3.5-9B zero-shot) on TRIP Dev and Test."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from trip_common import build_items, extract_json, score, split_thinking
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("fewshot", "thinking", "larger", "thinking_sampled"),
        required=True,
    )
    parser.add_argument("--model", help="Optional model ID or local path override.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/paper_expansion/baselines",
    )
    args = parser.parse_args()

    plan_name = (
        "experiments/paper_expansion_thinking_sampled.json"
        if args.variant == "thinking_sampled"
        else "experiments/paper_expansion_inference.json"
    )
    plan_path = ROOT / plan_name
    plan = json.loads(plan_path.read_text())
    cfg = dict(plan["baselines"][args.variant])
    model_name = args.model or cfg["model"]
    if not Path(model_name).exists() and "Qwen3.5-9B" in model_name:
        model_name = "Qwen/Qwen3.5-9B"
    elif not Path(model_name).exists() and "Qwen3.5-2B" in model_name:
        model_name = "Qwen/Qwen3.5-2B"

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summaries = [out / f"{args.variant}_{split}.summary.json" for split in ("dev", "test")]
    if all(f.exists() and json.loads(f.read_text()).get("status") == "complete" for f in summaries):
        print(f"Baseline {args.variant} already evaluated in {out}")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_name)
    examples = plan["fewshot_examples"] if args.variant == "fewshot" else []
    llm = LLM(
        model_name,
        tensor_parallel_size=1,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        seed=595,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        enable_prefix_caching=True,
    )

    for split in ("dev", "test"):
        data = load(split)
        by_id = {r["example_id"]: r for r in data}
        items = build_items(data)
        prompts = []
        for item in items:
            msgs = []
            for ex in examples:
                msgs.append({"role": "user", "content": ex["prompt"]})
                msgs.append({"role": "assistant", "content": ex["target"]})
            msgs.append({"role": "user", "content": item["prompt"]})
            prompts.append(
                tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=cfg["thinking"],
                )
            )
        max_prompt = max(len(tok.encode(s, add_special_tokens=False)) for s in prompts)
        assert max_prompt + cfg["max_tokens"] <= 16384

        sampling_keys = ("temperature", "top_p", "top_k", "presence_penalty", "repetition_penalty", "min_p")
        params = {k: v for k, v in cfg.items() if k in sampling_keys}
        t0 = time.time()
        outputs = llm.generate(prompts, SamplingParams(max_tokens=cfg["max_tokens"], **params))

        rows = []
        for item, res in zip(items, outputs):
            sample = res.outputs[0]
            raw = sample.text
            think, answer = split_thinking(raw)
            obj = extract_json(answer)
            r = score(item, by_id[item["example_id"]], obj)
            r.update(
                example_id=item["example_id"],
                swap=item["swap"],
                gold_letter=item["gold_letter"],
                pred=obj,
                raw=raw,
                n_tokens=len(sample.token_ids),
                think_chars=len(think),
                truncated=sample.finish_reason == "length",
            )
            rows.append(r)

        path = out / f"{args.variant}_{split}.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(path)

        summary = dict(
            status="complete",
            variant=args.variant,
            split=split,
            n=len(rows),
            model=model_name,
            config=cfg,
            protocol_sha256=sha256(plan_path),
            predictions_sha256=sha256(path),
            seconds=time.time() - t0,
            **{
                m: sum(r[m] for r in rows) / len(rows)
                for m in ("accuracy", "consistency", "verif_strict", "truncated")
            },
        )
        path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
