#!/bin/bash
# Main reward comparison: same training settings, only the reward changes.
# --smoke runs two steps to check the environment before a full experiment.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/scripts/env.sh"
cd "$ROOT"
EXP=''; SEED=1; MODE=answer; MODEL=Qwen/Qwen3.5-2B; SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      echo 'Usage: bash scripts/run_formal_rl.sh --exp NAME --mode answer|answer_conflict|tiered'
      echo '       [--seed 1|2|3] [--model MODEL_OR_CHECKPOINT] [--smoke]'
      echo 'Uses two allocated GPUs, 200 steps, KL coefficient 0.001 and a 512-token response limit.'
      echo 'Set CUDA_VISIBLE_DEVICES before running on a standalone server.'
      exit 0 ;;
    --exp) EXP="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "Unknown formal option: $1" >&2; exit 2 ;;
  esac
done
[[ "$EXP" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'A simple --exp name is required' >&2; exit 2; }
[[ "$MODE" == answer || "$MODE" == answer_conflict || "$MODE" == tiered ]] || exit 2
ARGS=(--exp "$EXP" --seed "$SEED" --mode "$MODE" --model "$MODEL" --gpus 2 --steps 200 --data rl
  actor_rollout_ref.actor.fsdp_config.param_offload=false
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false
  actor_rollout_ref.actor.use_kl_loss=true
  actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl)
if [[ "$SMOKE" == 1 ]]; then ARGS+=(--smoke); fi
bash "$ROOT/scripts/run_grpo.sh" "${ARGS[@]}"
if [[ "$SMOKE" == 0 ]]; then
  export PYTHONPATH="$ROOT/scripts/patches:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
  "$PY" -m verl.model_merger merge --backend fsdp \
    --local_dir "$ROOT/checkpoints/$EXP/global_step_200/actor" \
    --target_dir "$ROOT/checkpoints/$EXP/hf_step200"
  "$PY" - "$EXP" <<'PY'
import json
from pathlib import Path
import sys
from verl.model_merger.output_validation import validate_hf_model_output
name = sys.argv[1]
model = Path('checkpoints') / name / 'hf_step200'
validate_hf_model_output(model)
val = Path('outputs') / name / 'val/200.jsonl'
rows = [json.loads(line) for line in val.read_text().splitlines()]
assert len(rows) == 644, f'Incomplete final development evaluation: {len(rows)}'
summary = {'experiment': name, 'steps': 200, 'n': len(rows), 'hf_model': str(model.resolve()),
           'test_used': False, 'status': 'training_validation_and_export_complete'}
for key in ('accuracy', 'consistency', 'verif_strict', 'format_ok'):
    summary[key] = sum(float(row[key]) for row in rows) / len(rows)
(Path('outputs') / name / 'formal_completed.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
PY
fi
