"""SFT + {Answer, Answer+Conflict, Full Explanation} RL with Dev checkpoint selection.

Supplementary experiment: starts from checkpoints/<sft_prefix>_s{seed}/hf_model (also the KL reference),
trains for 200 GRPO updates with Dev validation and checkpoint saving every 50 updates, selects the best
checkpoint on Dev by the metric targeted by the run's reward (A for Answer RL, C for Answer+Conflict RL,
V for Full Explanation RL; ties broken in favor of the later step), and evaluates the selected checkpoint
on Dev and Test.

Usage:
    python scripts/run_select_rl.py --method answer|conflict|full --seed 1|2|3 --scratch-root DIR
        [--sft-prefix supp_sft] [--gpus 1] [--offload] [--low-mem] [hydra overrides...]
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS, EVERY = 200, 50
CANDIDATES = list(range(EVERY, STEPS + 1, EVERY))
MODES = {"answer": "answer", "conflict": "answer_conflict", "full": "tiered"}
SELECT_BY = {"answer": "accuracy", "conflict": "consistency", "full": "verif_strict"}
DEV_N, TEST_N = 644, 702

LOW_MEM = [
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048",
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=2048",
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.20",
    "actor_rollout_ref.rollout.max_num_seqs=64",
    "actor_rollout_ref.rollout.max_num_batched_tokens=4096",
    "actor_rollout_ref.ref.fsdp_config.param_offload=true",
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2048",
]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dev_scores(out, step):
    path = out / "val" / f"{step}.jsonl"
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != DEV_N:
        return None
    s = {k: sum(float(r[k]) for r in rows) / DEV_N for k in ("accuracy", "consistency", "verif_strict", "format_ok")}
    s["avg"] = (s["accuracy"] + s["consistency"] + s["verif_strict"]) / 3
    return s


def nonfinite_updates(out):
    path = out / "metrics.jsonl"
    bad = set()
    if path.is_file():
        text = path.read_text()
        for line in text[: text.rfind("\n") + 1].splitlines():
            row = json.loads(line) if line.strip() else {}
            d = row.get("data", {})
            if "actor/grad_norm" in d and any(
                not isinstance(d.get(k), (int, float)) or not math.isfinite(d[k])
                for k in ("actor/grad_norm", "actor/loss")
            ):
                bad.add(row["step"])
    return sorted(bad)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=sorted(MODES))
    p.add_argument("--seed", required=True, type=int, choices=(1, 2, 3))
    p.add_argument("--scratch-root", required=True, type=Path)
    p.add_argument("--sft-prefix", default="supp_sft", help="Prefix of SFT checkpoint dirs under checkpoints/")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--offload", action="store_true", help="CPU parameter/optimizer offload for <=48 GB GPUs")
    p.add_argument("--low-mem", action="store_true", help="Single-GPU rollout/token memory overrides")
    p.add_argument("--skip-eval", action="store_true")
    args, extra = p.parse_known_args()

    exp = f"sel_sft_{args.method}_s{args.seed}"
    mode = MODES[args.method]
    init = ROOT / "checkpoints" / f"{args.sft_prefix}_s{args.seed}" / "hf_model"
    if not (init / "config.json").is_file():
        sys.exit(f"missing SFT checkpoint {init}")
    out = ROOT / "outputs" / exp
    ckpt = ROOT / "checkpoints" / exp
    scratch = args.scratch_root.resolve() / exp
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    identity = dict(
        experiment=exp,
        method=args.method,
        mode=mode,
        seed=args.seed,
        init=str(init),
        steps=STEPS,
        test_freq=EVERY,
        save_freq=EVERY,
    )
    owner = scratch / "experiment_owner.json"
    if owner.exists():
        if json.loads(owner.read_text()) != identity:
            sys.exit(f"{scratch} belongs to another configuration")
    elif any(scratch.iterdir()):
        sys.exit(f"refusing to use unmarked non-empty {scratch}")
    else:
        save(owner, identity)

    record_path = out / "select_run_record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else dict(identity, attempts=[])
    record["attempts"].append(
        dict(
            host=socket.gethostname(),
            started_at_utc=now(),
            gpus=args.gpus,
            offload=args.offload,
            low_mem=args.low_mem,
            extra=extra,
            visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
    )
    save(record_path, record)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/scripts/patches:{ROOT}/scripts" + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("HF_HUB_OFFLINE", "0")

    trained = all(dev_scores(out, s) for s in CANDIDATES) and all(
        (scratch / f"global_step_{s}" / "actor").is_dir() or (ckpt / f"hf_step{s}" / "config.json").is_file()
        for s in CANDIDATES
    )
    if not trained:
        off = "true" if args.offload else "false"
        cmd = [
            "bash",
            str(ROOT / "scripts/run_grpo.sh"),
            "--exp",
            exp,
            "--seed",
            str(args.seed),
            "--mode",
            mode,
            "--model",
            str(init),
            "--gpus",
            str(args.gpus),
            "--steps",
            str(STEPS),
            "--test-freq",
            str(EVERY),
            "--data",
            "rl",
            f"actor_rollout_ref.actor.fsdp_config.param_offload={off}",
            f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={off}",
            "actor_rollout_ref.actor.use_kl_loss=true",
            "actor_rollout_ref.actor.kl_loss_coef=0.001",
            "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            f"trainer.save_freq={EVERY}",
            f"trainer.max_actor_ckpt_to_keep={len(CANDIDATES)}",
            f"trainer.default_local_dir={scratch}",
        ]
        cmd += (LOW_MEM if args.low_mem else []) + extra
        if (scratch / f"global_step_{STEPS}").is_dir():
            cmd.append("trainer.val_only=true")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    missing = [s for s in CANDIDATES if not dev_scores(out, s)]
    if missing:
        sys.exit(f"Dev validation incomplete for steps {missing}")

    for s in CANDIDATES:
        target = ckpt / f"hf_step{s}"
        if (target / "config.json").is_file() and (target / "export_ok.json").is_file():
            continue
        src = scratch / f"global_step_{s}" / "actor"
        if not src.is_dir():
            sys.exit(f"checkpoint {src} missing and not exported")
        if target.exists():
            shutil.rmtree(target)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(src),
                "--target_dir",
                str(target),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from verl.model_merger.output_validation import "
                "validate_hf_model_output; validate_hf_model_output(sys.argv[1])",
                str(target),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        save(
            target / "export_ok.json",
            dict(
                step=s,
                exported_at_utc=now(),
                host=socket.gethostname(),
                files={f.name: f.stat().st_size for f in sorted(target.iterdir()) if f.is_file()},
            ),
        )

    metric = SELECT_BY[args.method]
    dev = {s: dev_scores(out, s) for s in CANDIDATES}
    best = max(CANDIDATES, key=lambda s: (dev[s][metric], s))
    bad = nonfinite_updates(out)
    selection = dict(
        experiment=exp,
        method=args.method,
        seed=args.seed,
        selection_metric=metric,
        tie_break="later step",
        candidates={str(s): dev[s] for s in CANDIDATES},
        best_step=best,
        best_model=str(ckpt / f"hf_step{best}"),
        sft_dev=dev_scores(out, 0),
        nonfinite_updates=bad,
        selected_at_utc=now(),
    )
    save(out / "selection.json", selection)
    print(
        json.dumps({k: selection[k] for k in ("experiment", "selection_metric", "best_step", "nonfinite_updates")}),
        flush=True,
    )

    if scratch.exists() and all((ckpt / f"hf_step{s}" / "export_ok.json").is_file() for s in CANDIDATES):
        if json.loads(owner.read_text()) != identity or scratch.parent != args.scratch_root.resolve():
            sys.exit("scratch ownership changed; leaving it intact")
        shutil.rmtree(scratch)

    if not args.skip_eval:
        ev = ROOT / "results" / "select" / "evaluations"
        ev.mkdir(parents=True, exist_ok=True)
        name = f"{exp}_best"
        summaries = {}
        for split, n in (("dev", DEV_N), ("test", TEST_N)):
            summ = ev / f"{name}_full_{split}.summary.json"
            done = summ.is_file() and json.loads(summ.read_text()).get("model") == selection["best_model"]
            if not done:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/run_eval.py"),
                        "--model",
                        selection["best_model"],
                        "--name",
                        name,
                        "--split",
                        split,
                        "--mode",
                        "full",
                        "--backend",
                        "vllm",
                        "--tp",
                        "1",
                        "--max_tokens",
                        "512",
                        "--out_dir",
                        str(ev),
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
                s = json.loads(summ.read_text())
                s.update(
                    model=selection["best_model"],
                    best_step=best,
                    selection_metric=metric,
                    predictions_sha256=sha(ev / f"{name}_full_{split}.jsonl"),
                    completed_at_utc=now(),
                )
                if s.get("n") != n:
                    sys.exit(f"{split} evaluation covers {s.get('n')} inputs, expected {n}")
                save(summ, s)
            summaries[split] = json.loads(summ.read_text())
        selection["evaluation"] = {
            k: {m: v.get(m) for m in ("n", "accuracy", "consistency", "verif_strict")} for k, v in summaries.items()
        }
        save(out / "selection.json", selection)

    record["attempts"][-1]["finished_at_utc"] = now()
    save(record_path, record)
    save(out / "select_done.json", dict(status="complete", best_step=best, finished_at_utc=now(), evaluated=not args.skip_eval))
    print("DONE", exp, flush=True)


if __name__ == "__main__":
    main()
