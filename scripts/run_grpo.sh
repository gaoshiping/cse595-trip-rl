#!/bin/bash
# Train TRIP with GRPO using verl. See docs/B_REWARDS.md for the main comparison.
#
#   run_grpo.sh --exp NAME [--seed N] [--mode answer|answer_conflict|tiered|answer_nofmt|rf_answer|rf_locate] [--data rl|rl_rf] [--model M] [--steps N] [--gpus N] [--smoke] [hydra overrides...]
#
# Validation = ClozeDev (644 prompts, both orders), greedy, every --test-freq steps (and before training);
# three-tier metrics come out as val-aux/trip/<metric>/mean@1 in outputs/<exp>/metrics.jsonl.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
. "$ROOT/scripts/env.sh"

EXP=""; SEED=1; MODE=answer; DATA=rl; RESUME=auto; MODEL=Qwen/Qwen3.5-2B; STEPS=200; TEST_FREQ=25; NGPU=2; SMOKE=""; EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      echo 'Usage: bash scripts/run_grpo.sh [--exp NAME] [--seed N] [--mode MODE]'
      echo '       [--model MODEL] [--steps N] [--gpus N] [--test-freq N] [--smoke] [Hydra overrides...]'
      echo 'Main reward modes: answer, answer_conflict, tiered.'
      echo 'For the matched 200-step comparison, use scripts/run_formal_rl.sh.'
      exit 0 ;;
    --exp) EXP="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --test-freq) TEST_FREQ="$2"; shift 2 ;;
    --gpus) NGPU="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[[ -n "$EXP" ]] || EXP="grpo_${MODE}_s${SEED}"
[[ "$EXP" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use letters, digits, underscores or hyphens in --exp.' >&2; exit 2; }

TRAIN_BS=32; MINI_BS=16; N=8; VAL_MAX=-1; TRAIN_MAX=-1; SAVE_FREQ=50  # checkpoint every 50 steps (keep 1) so an interrupted run resumes
if [[ -n "$SMOKE" ]]; then
  TRAIN_BS=8; MINI_BS=8; N=4; STEPS=2; TEST_FREQ=1; VAL_MAX=16; TRAIN_MAX=32; SAVE_FREQ=-1; RESUME=disable
fi

OUT="$ROOT/outputs/$EXP"; mkdir -p "$OUT"
export TENSORBOARD_DIR="$OUT/tb"
export VERL_FILE_LOGGER_PATH="$OUT/metrics.jsonl"
TRIP_RUN_HASH=$(printf '%s' "$ROOT/$EXP" | md5sum | cut -c1-8)
# A short, per-run directory keeps Ray socket paths within the OS length limit.
export RAY_TMPDIR="${TRIP_RAY_TMPDIR:-${TMPDIR:-/tmp}/trip_${UID}_${TRIP_RUN_HASH}}"
export RAY_ADDRESS=local  # always start a private Ray cluster so concurrent runs do not share one
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

ARGS=(
  trainer.use_v1=False
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=true algorithm.use_kl_in_reward=false
  data.train_files="$ROOT/data/$DATA/train.parquet" data.val_files="$ROOT/data/$DATA/dev.parquet"
  data.train_batch_size=$TRAIN_BS data.max_prompt_length=1024 data.max_response_length=512
  data.train_max_samples=$TRAIN_MAX data.val_max_samples=$VAL_MAX
  data.filter_overlong_prompts=true data.dataloader_num_workers=4 data.seed=$SEED
  +data.apply_chat_template_kwargs.enable_thinking=false
  actor_rollout_ref.model.path=$MODEL
  actor_rollout_ref.model.use_remove_padding=true actor_rollout_ref.model.enable_gradient_checkpointing=true
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BS
  actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
  actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.loss_agg_mode=token-mean
  actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]"
  actor_rollout_ref.ref.strategy=fsdp2
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.seed=$SEED
  actor_rollout_ref.rollout.n=$N actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 actor_rollout_ref.rollout.max_model_len=1600
  actor_rollout_ref.rollout.max_num_seqs=256 actor_rollout_ref.rollout.max_num_batched_tokens=16384
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
  actor_rollout_ref.rollout.free_cache_engine=true
  actor_rollout_ref.rollout.val_kwargs.do_sample=false actor_rollout_ref.rollout.val_kwargs.n=1
  actor_rollout_ref.rollout.val_kwargs.temperature=0
  reward.custom_reward_function.path="$ROOT/scripts/verl_reward_trip.py" reward.custom_reward_function.name=compute_score
  +reward.custom_reward_function.reward_kwargs.mode=$MODE
  reward.num_workers=4
  trainer.n_gpus_per_node=$NGPU trainer.nnodes=1 "trainer.logger=[console,tensorboard,file]"
  trainer.project_name=trip_pilot trainer.experiment_name="$EXP" trainer.resume_mode=$RESUME
  trainer.total_epochs=100 trainer.total_training_steps=$STEPS trainer.test_freq=$TEST_FREQ trainer.save_freq=$SAVE_FREQ
  trainer.max_actor_ckpt_to_keep=1 trainer.val_before_train=true
  trainer.validation_data_dir="$OUT/val" trainer.rollout_data_dir="$OUT/rollouts" trainer.default_local_dir="$ROOT/checkpoints/$EXP"
  +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init._temp_dir="$RAY_TMPDIR"
  +ray_kwargs.ray_init.object_store_memory=8000000000 ray_kwargs.ray_init.num_cpus=16
  +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="$ROOT/scripts/patches:$ROOT/scripts"
  "+ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE='$HF_HUB_OFFLINE'"
  hydra.run.dir="$OUT/hydra"
)

echo "=== $(date -Is) EXP=$EXP MODE=$MODE SEED=$SEED MODEL=$MODEL STEPS=$STEPS ===" | tee -a "$OUT/train.log"
cd "$ROOT"
export PYTHONPATH="$ROOT/scripts/patches:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$OUT/train.log"
echo "=== $(date -Is) finished EXP=$EXP exit=${PIPESTATUS[0]} ===" | tee -a "$OUT/train.log"
