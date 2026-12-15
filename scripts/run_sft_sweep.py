"""SFT data-fraction sweep: SFT on 10/25/50% of the 858 SFT examples, then Full Explanation RL.

Supplementary experiment: subsets are nested (10% in 25% in 50%), drawn by story pair (both presentation
orders of a pair stay together) with a fixed shuffle (seed 595). SFT uses scripts/run_sft.py defaults;
subsequent RL runs 200 GRPO updates with Full Explanation reward and KL 0.001.

Usage:
    python scripts/run_sft_sweep.py --frac 10|25|50 --seed 1 --scratch-root DIR
        [--gpus 1] [--offload] [--low-mem] [--sft-only] [hydra overrides...]
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sft"
TEST_N = 702


def make_subset(frac):
    dst = ROOT / f"data/sft_frac{frac}"
    if (dst / "manifest.json").is_file():
        return dst
    if not (SRC / "train.jsonl").is_file():
        sys.exit(f"Missing {SRC / 'train.jsonl'}. Run python scripts/prep_sft_data.py first.")
    rows = [json.loads(line) for line in (SRC / "train.jsonl").open()]
    pairs = sorted({r["example_id"] for r in rows})
    random.Random(595).shuffle(pairs)
    keep = set(pairs[: round(len(pairs) * frac / 100)])
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with (tmp / "train.jsonl").open("w") as f:
        for r in rows:
            if r["example_id"] in keep:
                f.write(json.dumps(r) + "\n")
    shutil.copy(SRC / "dev.jsonl", tmp / "dev.jsonl")
    man = json.loads((SRC / "manifest.json").read_text())
    man["subset"] = dict(
        fraction_percent=frac,
        pairs=len(keep),
        rows=2 * len(keep),
        of_pairs=len(pairs),
        rule="nested: first k pairs of sorted example_ids shuffled by random.Random(595)",
    )
    (tmp / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    tmp.rename(dst)
    return dst


def evaluate(model, name, env):
    ev = ROOT / "results/sweep/evaluations"
    summ = ev / f"{name}_full_test.summary.json"
    if summ.is_file() and json.loads(summ.read_text()).get("n") == TEST_N:
        return json.loads(summ.read_text())
    ev.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_eval.py"),
            "--model",
            str(model),
            "--name",
            name,
            "--split",
            "test",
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
    if s.get("n") != TEST_N:
        sys.exit(f"{name}: Test covers {s.get('n')} inputs, expected {TEST_N}")
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frac", type=int, required=True, choices=(10, 25, 50))
    p.add_argument("--seed", type=int, default=1, choices=(1, 2, 3))
    p.add_argument("--scratch-root", type=Path, required=True)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--offload", action="store_true")
    p.add_argument("--low-mem", action="store_true")
    p.add_argument("--sft-only", action="store_true")
    args, extra = p.parse_known_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_select_rl import LOW_MEM

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}/scripts/patches:{ROOT}/scripts" + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("HF_HUB_OFFLINE", "0")

    data = make_subset(args.frac)
    sft = f"sweep_sft{args.frac}_s{args.seed}"
    init = ROOT / "checkpoints" / sft / "hf_model"
    if not (ROOT / "outputs" / sft / "completed.json").is_file():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_sft.py"),
                "--exp",
                sft,
                "--data-dir",
                str(data),
                "--seed",
                str(args.seed),
                "--overwrite-incomplete",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    evaluate(init, sft, env)
    if args.sft_only:
        return

    exp = f"sweep_sft{args.frac}_full_s{args.seed}"
    out = ROOT / "outputs" / exp
    final = ROOT / "checkpoints" / exp / "hf_step200"
    scratch = args.scratch_root.resolve() / exp
    scratch.mkdir(parents=True, exist_ok=True)
    if not (final / "config.json").is_file():
        if not (out / "val" / "200.jsonl").is_file():
            off = "true" if args.offload else "false"
            cmd = [
                "bash",
                str(ROOT / "scripts/run_grpo.sh"),
                "--exp",
                exp,
                "--seed",
                str(args.seed),
                "--mode",
                "tiered",
                "--model",
                str(init),
                "--gpus",
                str(args.gpus),
                "--steps",
                "200",
                "--test-freq",
                "25",
                "--data",
                "rl",
                f"actor_rollout_ref.actor.fsdp_config.param_offload={off}",
                f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={off}",
                "actor_rollout_ref.actor.use_kl_loss=true",
                "actor_rollout_ref.actor.kl_loss_coef=0.001",
                "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
                "trainer.save_freq=50",
                "trainer.max_actor_ckpt_to_keep=1",
                f"trainer.default_local_dir={scratch}",
            ]
            cmd += (LOW_MEM if args.low_mem else []) + extra
            if (scratch / "global_step_200").is_dir():
                cmd.append("trainer.val_only=true")
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        src = scratch / "global_step_200" / "actor"
        if not src.is_dir():
            sys.exit(f"{src} missing")
        shutil.rmtree(final, ignore_errors=True)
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
                str(final),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    s = evaluate(final, exp, env)
    shutil.rmtree(scratch, ignore_errors=True)
    (out / "sweep_done.json").write_text(
        json.dumps({k: s.get(k) for k in ("n", "accuracy", "consistency", "verif_strict")}, indent=2) + "\n"
    )
    print("DONE", exp, flush=True)


if __name__ == "__main__":
    main()
