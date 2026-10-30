"""Evaluate frozen TRIP challenge pairs with the project's prompt and scorer.

The dev-derived perturbations and authored context contrasts are summarized
separately. No test-set loading, model selection, or corpus modification occurs.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

from trip_common import build_items, extract_json, score, split_thinking, well_formed

METRICS = ("accuracy", "consistency", "verif_strict")
ROOT = Path(__file__).resolve().parents[1]


def offline_mode():
    """Allow first-use downloads unless the user explicitly requests HF offline mode."""
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}


def atomic_json(path, value):
    """Replace only a fully written JSON file, so interrupted runs remain readable."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def frozen_corpus_hash(path, marker):
    """Require both the data manifest and the independent frozen-run marker."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads(path.with_name("manifest.json").read_text())
    frozen = json.loads(marker.read_text())
    if manifest.get("sha256") != digest or frozen.get("frozen_sha256") != digest:
        raise ValueError("Challenge corpus does not match its manifest and frozen marker")
    return digest


def evaluation_config(args, corpus_sha):
    """Record inputs needed to reuse completed predictions without mixing runs."""
    config = {k: getattr(args, k) for k in (
        "name", "model", "backend", "tp", "max_tokens", "max_model_len",
        "gpu_memory_utilization", "batch_size", "limit")}
    config.update(data=str(args.data.resolve()), corpus_sha256=corpus_sha,
                  greedy=True, enable_thinking=False, prompt_mode="full")
    model_path = Path(args.model)
    if model_path.is_dir():
        config["model"] = str(model_path.resolve())
        # Detect a replaced local checkpoint without rereading gigabytes of weights.
        files = sorted(p for p in model_path.iterdir() if p.is_file() and
                       (p.suffix in (".safetensors", ".bin", ".json", ".model")))
        config["local_model_files"] = {p.name: {"size": p.stat().st_size,
                                              "mtime_ns": p.stat().st_mtime_ns} for p in files}
    return config


def archive_attempt(paths, output, reason):
    present = [p for p in paths if p.exists()]
    if not present:
        return None
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = output.parent / "_attempts" / output.stem / stamp
    destination.mkdir(parents=True, exist_ok=False)
    for p in present:
        shutil.move(str(p), str(destination / p.name))
    atomic_json(destination / "archive_reason.json", {"reason": reason, "archived_at_utc": stamp})
    print(f"Archived previous attempt to {destination}: {reason}", flush=True)
    return destination


def prepare_attempt(output, summary_path, config, expected_items, overwrite=False):
    """Return a verified completed cache, or preserve stale artifacts and retry."""
    run_path = output.with_suffix(".run.json")
    paths = [output, output.with_suffix(".tmp"), summary_path,
             summary_path.with_suffix(summary_path.suffix + ".tmp"), run_path,
             run_path.with_suffix(run_path.suffix + ".tmp")]
    expected_keys = {(x["example_id"], x["swap"]) for x in expected_items}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except (ValueError, OSError):
            summary = None
        if isinstance(summary, dict) and summary.get("status") == "complete":
            if summary.get("evaluation_config") != config:
                if not overwrite:
                    raise ValueError("Completed challenge results have different model/data/CLI settings; use a new --name or explicit --overwrite")
            else:
                try:
                    predictions = [json.loads(s) for s in output.read_text().splitlines() if s.strip()]
                    valid = (summary.get("n_inputs") == len(expected_items) == len(predictions)
                             and sum(v["n_inputs"] for v in summary["by_variant"].values()) == len(expected_items)
                             and isinstance(summary["paired_perturbations"], dict)
                             and isinstance(summary["context_contrasts"], dict)
                             and {(r["example_id"], r["swap"]) for r in predictions} == expected_keys
                             and summary.get("predictions_sha256") == hashlib.sha256(output.read_bytes()).hexdigest())
                except (OSError, ValueError, KeyError, TypeError):
                    valid = False
                if valid and not overwrite:
                    print(f"Using verified completed challenge results: {summary_path}", flush=True)
                    return summary
        elif isinstance(summary, dict) and summary.get("n_inputs") is not None and "evaluation_config" not in summary:
            if not overwrite:
                raise ValueError("Existing legacy summary cannot be matched safely to current model/data/CLI; use a new --name or explicit --overwrite")
    archive_attempt(paths, output, "explicit rerun" if overwrite else "incomplete or invalid prior attempt")
    atomic_json(run_path, {"status": "running", "evaluation_config": config,
                           "expected_inputs": len(expected_items),
                           "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    return None


def read_data(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert len({r["example_id"] for r in rows}) == len(rows), "Duplicate example IDs"
    return rows


def basic_summary(rows):
    """Report per-input scores and whether both A/B display orders are correct."""
    n = len(rows)
    out = {"n_inputs": n}
    for key in (*METRICS, "format_ok", "parsed", "truncated"):
        out[key] = sum(r[key] for r in rows)/n if n else None
    paired = defaultdict(list)
    for r in rows:
        paired[r["example_id"]].append(r)
    out["n_pairs"] = len(paired)
    for key in METRICS:
        out[key + "_both_orders"] = (sum(len(v) == 2 and all(x[key] for x in v)
                                                    for v in paired.values())/len(paired)) if paired else None
    return out


def cluster_intervals(rows, iterations=1000, seed=595):
    """Resample story families together, because their variants are related."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    clusters = [[len(v)] + [sum(x[m] for x in v) for m in METRICS] for v in groups.values()]
    if not clusters:
        return {}
    rng = random.Random(seed)
    samples = {k: [] for k in METRICS}
    for _ in range(iterations):
        sample = [rng.choice(clusters) for _ in clusters]
        n = sum(v[0] for v in sample)
        for i,k in enumerate(METRICS, 1):
            samples[k].append(sum(v[i] for v in sample)/n)
    return {k: [sorted(v)[int(.025*iterations)], sorted(v)[min(iterations-1,int(.975*iterations))]]
            for k,v in samples.items()}


def summarize(rows):
    """Keep conditions separate and compare each change with its own original."""
    variants = defaultdict(list)
    for r in rows:
        variants[r["variant"]].append(r)
    summary = {"by_variant": {k: basic_summary(v) for k,v in variants.items()}}
    for k,v in variants.items():
        summary["by_variant"][k]["cluster_bootstrap_95pct"] = cluster_intervals(v)
    source = {(r["source_id"],r["swap"]):r for r in rows if r["variant"] == "original"}
    paired = {}
    for kind in ("paraphrase", "distractor"):
        pairs = [(source[(r["source_id"],r["swap"])],r) for r in variants[kind]
                 if (r["source_id"],r["swap"]) in source]
        paired[kind] = {"n_paired_inputs": len(pairs)}
        for metric in METRICS:
            initial_correct = [(a,b) for a,b in pairs if a[metric]]
            paired[kind][metric] = {
                "change": sum(b[metric]-a[metric] for a,b in pairs)/len(pairs) if pairs else None,
                "both_correct": sum(a[metric] and b[metric] for a,b in pairs)/len(pairs) if pairs else None,
                "retained_given_original_correct": sum(b[metric] for a,b in initial_correct)/len(initial_correct) if initial_correct else None,
                "original_correct_denominator": len(initial_correct)}
    summary["paired_perturbations"] = paired
    context = defaultdict(list)
    for r in variants["context_contrast"]:
        context[(r["group_id"],r["swap"])].append(r)
    all_orders = defaultdict(list)
    for r in variants["context_contrast"]:
        all_orders[r["group_id"]].append(r)
    summary["context_contrasts"] = {"n_groups": len(all_orders), "n_group_order_units":len(context)}
    for metric in METRICS:
        summary["context_contrasts"][metric + "_both_versions"] = (
            sum(len(v)==2 and all(x[metric] for x in v) for v in context.values())/len(context)) if context else None
        summary["context_contrasts"][metric + "_both_versions_both_orders"] = (
            sum(len(v)==4 and all(x[metric] for x in v) for v in all_orders.values())/len(all_orders)) if all_orders else None
    return summary


def hf_generate(args, tok, prompts):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        local_files_only=offline_mode()).eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = getattr(model.generation_config,"eos_token_id",None)
    eos = set(eos if isinstance(eos,list) else [eos])
    eos.add(tok.eos_token_id)
    outs = []
    for start in range(0,len(prompts),args.batch_size):
        enc = tok(prompts[start:start+args.batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.no_grad():
            generated = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=False)
        for row in generated[:,enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            stopped = any(t in eos for t in ids)
            valid = ids[:next((i+1 for i,t in enumerate(ids) if t in eos),len(ids))]
            outs.append((tok.decode(valid,skip_special_tokens=True),len(valid),"stop" if stopped else "length"))
        print(f"Generated {len(outs)}/{len(prompts)}",flush=True)
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--data",type=Path,default=Path("data/challenge/challenge_v1.jsonl"))
    p.add_argument("--frozen_marker",type=Path,default=ROOT/"experiments/challenge_frozen.json")
    p.add_argument("--out_dir",type=Path,default=Path("results/formal/challenge_eval"))
    p.add_argument("--backend",choices=["vllm","hf"],default="vllm")
    p.add_argument("--tp",type=int,default=1)
    p.add_argument("--max_tokens",type=int,default=512)
    p.add_argument("--max_model_len",type=int,default=2048)
    p.add_argument("--gpu_memory_utilization",type=float,default=.8)
    p.add_argument("--batch_size",type=int,default=16)
    p.add_argument("--limit",type=int,help="Smoke-test pair limit; partial summary marked explicitly")
    p.add_argument("--dry_run",action="store_true")
    p.add_argument("--overwrite",action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be a positive number of story pairs")
    assert re.fullmatch(r"[A-Za-z0-9_.-]+",args.name), "Use a plain experiment name"
    data = read_data(args.data)
    corpus_sha = frozen_corpus_hash(args.data, args.frozen_marker)
    if args.limit:
        data=data[:args.limit]
    items=build_items(data,"full")
    if args.dry_run:
        print(json.dumps({"pairs":len(data),"prompts":len(items),"sha256":corpus_sha,
                          "human_review_status":"pending", "partial":bool(args.limit)},indent=2))
        return
    args.out_dir.mkdir(parents=True,exist_ok=True)
    output=args.out_dir/(args.name+"_challenge.jsonl")
    summary_path=args.out_dir/(args.name+"_challenge.summary.json")
    lock = open(output.with_suffix(".lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = evaluation_config(args, corpus_sha)
    cached = prepare_attempt(output, summary_path, config, items, args.overwrite)
    if cached is not None:
        print(json.dumps({"status": "cached", "summary": str(summary_path),
                          "n_inputs": cached["n_inputs"]}, indent=2))
        return
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=offline_mode())
    prompts=[tok.apply_chat_template([{"role":"user","content":it["prompt"]}],tokenize=False,
                                    add_generation_prompt=True,enable_thinking=False) for it in items]
    lengths=[len(tok(x,add_special_tokens=False)["input_ids"]) for x in prompts]
    assert max(lengths)+args.max_tokens <= args.max_model_len, "Increase --max_model_len to avoid truncating prompts"
    start=time.time()
    if args.backend=="vllm":
        # vLLM's Hugging Face loader also respects HF_HUB_OFFLINE; do not force it.
        from vllm import LLM,SamplingParams
        llm=LLM(args.model,tensor_parallel_size=args.tp,max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,enable_prefix_caching=True,seed=0,
                limit_mm_per_prompt={"image":0,"video":0,"audio":0})
        sampling=SamplingParams(temperature=0,max_tokens=args.max_tokens)
        outs=[(o.outputs[0].text,len(o.outputs[0].token_ids),o.outputs[0].finish_reason)
              for o in llm.generate(prompts,sampling)]
    else:
        outs=hf_generate(args,tok,prompts)
    by_id={x["example_id"]:x for x in data}
    rows=[]
    for item,(raw,n_tokens,finish) in zip(items,outs):
        ex=by_id[item["example_id"]]
        _,answer=split_thinking(raw)
        pred=extract_json(answer)
        result=score(item,ex,pred)
        result.update({k:ex.get(k) for k in ("source_id","source_base_id","group_id","variant","context_version")})
        result.update(example_id=ex["example_id"],swap=item["swap"],gold_letter=item["gold_letter"],
                      pred=pred,raw=raw,n_tokens=n_tokens,truncated=finish=="length",format_ok=well_formed(pred))
        rows.append(result)
    assert len(rows)==len(items)
    # A long model job must still be using the same frozen corpus at publication.
    if frozen_corpus_hash(args.data, args.frozen_marker) != corpus_sha:
        raise ValueError("Challenge corpus changed during evaluation")
    temp=output.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    temp.replace(output)
    summary=summarize(rows)
    summary.update(name=args.name,model=args.model,n_inputs=len(rows),corpus_sha256=corpus_sha,
                   seconds=round(time.time()-start,2),partial=bool(args.limit),
                   max_tokens=args.max_tokens,max_prompt_tokens=max(lengths),greedy=True,
                   human_review_status="pending",
                   note="AI-authored/automatically transformed challenge; human review pending. Synthetic context contrasts are reported separately.")
    summary.update(status="complete", evaluation_config=config,
                   predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    atomic_json(summary_path, summary)
    atomic_json(output.with_suffix(".run.json"), {"status": "complete", "evaluation_config": config,
                "n_inputs": len(rows), "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
