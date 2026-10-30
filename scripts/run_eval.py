"""Evaluate a base or trained model on TRIP and save every prediction.

Use --mode full --split dev --max_tokens 512 for the main comparison.
The optional diff mode uses only the differing sentence as an earlier diagnostic.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trip_common import build_items, extract_json, score, split_thinking  # noqa: E402
from trip_data import load  # noqa: E402

def hf_generate(args, tok, prompts, sp):
    """Optional greedy Transformers backend for models unsupported by vLLM."""
    import torch
    from transformers import AutoModelForCausalLM
    assert sp.temperature == 0, "hf backend only implements greedy decoding"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for b in range(0, len(prompts), args.batch_size):
        enc = tok(prompts[b:b + args.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=sp.max_tokens, do_sample=False)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            ended = any(t in ids for t in ([tok.eos_token_id] + list(getattr(model.generation_config, "eos_token_id", []) or [])))
            ids = [t for t in ids if t != tok.pad_token_id]
            outs.append((tok.decode(ids, skip_special_tokens=True), len(ids), "stop" if ended else "length"))
        print(f"hf generate {len(outs)}/{len(prompts)}", flush=True)
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", default="full", choices=["full", "diff"])
    p.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="number of pairs (debug)")
    p.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    args = p.parse_args()

    from transformers import AutoTokenizer  # noqa: E402
    from vllm import LLM, SamplingParams  # noqa: E402

    data = load(args.split)
    if args.limit:
        data = data[:args.limit]
    ex_by_id = {d["example_id"]: d for d in data}
    items = build_items(data, args.mode)

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=args.thinking) for it in items]

    if args.thinking:
        # Qwen3.5 model card, thinking mode / general tasks
        sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
                            max_tokens=args.max_tokens or 12288, seed=0)
    else:
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens or 768)

    t0 = time.time()
    if args.backend == "vllm":
        llm = LLM(args.model, tensor_parallel_size=args.tp, max_model_len=16384, gpu_memory_utilization=0.85,
                  enable_prefix_caching=True, seed=0, limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
        t0 = time.time()
        outs = [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason)
                for o in llm.generate(prompts, sp)]
    else:
        outs = hf_generate(args, tok, prompts, sp)
    elapsed = time.time() - t0

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.name}_{args.mode}_{args.split}"
    rows = []
    with open(os.path.join(args.out_dir, f"{tag}.jsonl"), "w") as f:
        for it, (text, n_tok, finish) in zip(items, outs):
            think, ans = split_thinking(text)
            obj = extract_json(ans)
            r = score(it, ex_by_id[it["example_id"]], obj)
            r.update(example_id=it["example_id"], swap=it["swap"], gold_letter=it["gold_letter"], pred=obj,
                     n_tokens=n_tok, think_chars=len(think),
                     truncated=finish == "length", raw=text)
            rows.append(r)
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    summ = dict(name=args.name, model=args.model, mode=args.mode, split=args.split, thinking=args.thinking, n=n,
                seconds=round(elapsed, 1))
    for k in ("accuracy", "consistency", "verif_lenient", "verif_strict"):
        summ[k] = sum(r[k] for r in rows) / n
    summ["parse_fail"] = sum(not r["parsed"] for r in rows) / n
    summ["truncated"] = sum(r["truncated"] for r in rows) / n
    summ["mean_tokens"] = sum(r["n_tokens"] for r in rows) / n
    summ["mean_think_chars"] = sum(r["think_chars"] for r in rows) / n
    # position bias: how often the model answers "A"
    preds = [r["pred"].get("plausible") if isinstance(r["pred"], dict) else None for r in rows]
    summ["frac_pred_A"] = sum(x == "A" for x in preds) / n
    # pair-level: correct under both orders
    by = {}
    for r in rows:
        by.setdefault(r["example_id"], []).append(r["accuracy"])
    summ["pair_acc_both_orders"] = sum(all(v) for v in by.values()) / len(by)
    json.dump(summ, open(os.path.join(args.out_dir, f"{tag}.summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
