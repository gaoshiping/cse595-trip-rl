"""Response-only full language-model SFT for TRIP; one GPU, standard HF export.

Vision parameters stay frozen because these data contain no images. The original
multimodal architecture and weights are retained for compatibility with verl/vLLM.
Only annotated completion tokens (including end-of-turn) contribute to the loss.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]


def collate_rows(rows, pad_token_id):
    """Right-pad sequences while keeping prompt and padding labels ignored."""
    width = max(len(row["input_ids"]) for row in rows)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        if len(ids) != len(labels) or row["prompt_tokens"] <= 0:
            raise ValueError("Malformed tokenized row")
        if any(x != -100 for x in labels[:row["prompt_tokens"]]):
            raise ValueError("Prompt tokens must have ignored labels")
        if not any(x != -100 for x in labels):
            raise ValueError("A completion must contain supervised tokens")
        n_pad = width - len(ids)
        batch["input_ids"].append(ids + [pad_token_id] * n_pad)
        batch["labels"].append(labels + [-100] * n_pad)
        batch["attention_mask"].append([1] * len(ids) + [0] * n_pad)
    return {**{key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()},
            "response_start": min(row["prompt_tokens"] for row in rows)}


def completion_loss(model, batch):
    """Causal next-token loss, computing vocabulary logits only near completions."""
    start = batch["response_start"]
    # The token at start-1 predicts the first response token at start.
    keep = batch["input_ids"].shape[1] - start + 1
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    use_cache=False, logits_to_keep=keep)
    logits = outputs.logits[:, :-1, :]
    targets = batch["labels"][:, start:]
    if logits.shape[:2] != targets.shape:
        raise ValueError(f"Causal alignment mismatch: {logits.shape} / {targets.shape}")
    count = int(targets.ne(-100).sum().item())
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                             targets.reshape(-1), ignore_index=-100)
    return loss, count


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    weighted_loss, tokens = 0.0, 0
    for batch in loader:
        loss, count = completion_loss(model, to_device(batch, device))
        weighted_loss += float(loss) * count
        tokens += count
    model.train()
    return {"dev_completion_nll": weighted_loss / tokens, "dev_supervised_tokens": tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/sft")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-rule", choices=["final", "best-dev-nll"], default="final")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-incomplete", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("SFT requires a CUDA GPU; run this command on a CUDA-enabled machine")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("Positive epochs, batch size, and accumulation are required")
    if args.smoke:
        args.epochs, args.batch_size, args.grad_accum, args.max_steps = 1, 1, 2, 2
    out = ROOT / "outputs" / args.exp
    save = ROOT / "checkpoints" / args.exp / "hf_model"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").exists():
        raise FileExistsError(f"Completed run already exists: {out}")
    if (out / "run_manifest.json").exists() and not args.overwrite_incomplete:
        raise FileExistsError("Incomplete run exists; use a new experiment name or --overwrite-incomplete")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    from transformers import AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration, get_linear_schedule_with_warmup
    import transformers
    # Cached-only loading is controlled by HF_HUB_OFFLINE, not forced by this script.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    processor = AutoProcessor.from_pretrained(args.model)
    rows = {}
    for split in ("train", "dev"):
        rows[split] = [json.loads(line) for line in (args.data_dir / f"{split}.jsonl").read_text().splitlines()]
        if args.smoke:
            rows[split] = rows[split][:8]
    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "torch": torch.__version__, "transformers": transformers.__version__,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device": torch.cuda.get_device_name(0), "train_rows": len(rows["train"]),
                "dev_rows": len(rows["dev"]), "loss": "response-only causal next-token cross entropy",
                "frozen_modules": ["model.visual"], "data_manifest": json.loads((args.data_dir / "manifest.json").read_text()),
                "test_used": False, "save_path": str(save),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"event": "loading", "experiment": args.exp, "device": manifest["device"]}), flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    )
    for name, param in model.named_parameters():
        if name.startswith("model.visual."):
            param.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    manifest["parameters_total"] = sum(p.numel() for p in model.parameters())
    manifest["parameters_trainable"] = sum(p.numel() for p in parameters)
    generator = torch.Generator().manual_seed(args.seed)
    collate = lambda rs: collate_rows(rs, tokenizer.pad_token_id)
    train_loader = DataLoader(rows["train"], batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0, collate_fn=collate)
    dev_loader = DataLoader(rows["dev"], batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.95),
                                 weight_decay=args.weight_decay, fused=True)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(total_steps * args.warmup_ratio)), total_steps)
    manifest.update(optimizer_steps_planned=total_steps, effective_batch_size=args.batch_size * args.grad_accum)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metrics_file = open(out / "metrics.jsonl", "w", buffering=1)
    started = time.monotonic()
    def log(record):
        record.update(elapsed_seconds=time.monotonic() - started,
                      peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 1024**3)
        line = json.dumps(record)
        print(line, flush=True)
        metrics_file.write(line + "\n")
    best_nll, best_epoch, step, trained_tokens, seen_tokens = float("inf"), None, 0, 0, 0
    # Measure the same annotated development targets before and after each epoch.
    log({"event": "dev", "epoch": 0, "step": 0, **evaluate_loss(model, dev_loader, "cuda")})
    def export():
        # Retain the full HF architecture, including frozen vision weights and
        # processor metadata, so the checkpoint loads in both vLLM and verl.
        save.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(save)
        tokenizer.save_pretrained(save)
        (save / "sft_training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        sum_loss, updates = 0.0, 0
        for batch_index, batch in enumerate(train_loader):
            group_start = (batch_index // args.grad_accum) * args.grad_accum
            # The last accumulation group can contain fewer microbatches.
            group_size = min(args.grad_accum, len(train_loader) - group_start)
            batch = to_device(batch, "cuda")
            loss, n_tokens = completion_loss(model, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, microbatch {batch_index}")
            (loss / group_size).backward()
            sum_loss += float(loss.detach())
            updates += 1
            trained_tokens += n_tokens
            seen_tokens += int(batch["attention_mask"].sum().item())
            if (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == len(train_loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log({"event": "train", "epoch": epoch, "step": step,
                     "train_completion_nll": sum_loss / updates, "learning_rate": scheduler.get_last_lr()[0],
                     "grad_norm": float(grad_norm), "supervised_tokens_seen": trained_tokens,
                     "input_tokens_seen": seen_tokens})
                sum_loss, updates = 0.0, 0
                if step >= total_steps:
                    break
        result = evaluate_loss(model, dev_loader, "cuda")
        log({"event": "dev", "epoch": epoch, "step": step, **result})
        if result["dev_completion_nll"] < best_nll:
            best_nll, best_epoch = result["dev_completion_nll"], epoch
            if args.save_rule == "best-dev-nll":
                export()
        if step >= total_steps:
            break
    # The formal comparison uses the fixed final epoch; best-dev-nll remains
    # available for explicitly separate development experiments.
    if args.save_rule == "final":
        export()
    completed = {"experiment": args.exp, "steps": step, "last_epoch": epoch,
                 "save_rule": args.save_rule, "best_dev_nll": best_nll, "best_dev_epoch": best_epoch,
                 "saved_epoch": epoch if args.save_rule == "final" else best_epoch,
                 "last_dev_completion_nll": result["dev_completion_nll"],
                 "supervised_tokens_seen": trained_tokens, "input_tokens_seen": seen_tokens,
                 "seconds": time.monotonic() - started, "hf_model": str(save),
                 "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
                 "test_used": False}
    (out / "completed.json").write_text(json.dumps(completed, indent=2) + "\n")
    log({"event": "completed", **completed})
    metrics_file.close()


if __name__ == "__main__":
    main()
