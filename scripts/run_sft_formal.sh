#!/usr/bin/env bash
# Train SFT and evaluate all development inputs, with recovery for failed attempts.
# Usage: bash scripts/run_sft_formal.sh formal_sft_s1 --seed 1 --epochs 3 --lr 2e-5
# A completed matching SFT checkpoint is reused; an incomplete matching attempt is archived.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
. "$ROOT/scripts/env.sh"
EXP=${1:?Provide an experiment name}
shift
[[ "$EXP" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid experiment name' >&2; exit 2; }
mkdir -p outputs/locks
exec 9>"outputs/locks/$EXP.lock"
flock -n 9 || { echo "Experiment already running: $EXP" >&2; exit 75; }
# Allow first-use downloads unless the caller explicitly selects offline mode.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
ACTION=$("$PY" "$ROOT/scripts/prepare_sft_retry.py" --exp "$EXP" "$@")
if [[ "$ACTION" == train ]]; then
    "$PY" "$ROOT/scripts/run_sft.py" --exp "$EXP" "$@"
elif [[ "$ACTION" == done ]]; then
    echo "SFT and full development evaluation already complete: $EXP"
    exit 0
elif [[ "$ACTION" != evaluate ]]; then
    echo "Unexpected recovery action: $ACTION" >&2
    exit 2
fi
"$PY" "$ROOT/scripts/run_eval.py" --model "$ROOT/checkpoints/$EXP/hf_model" \
    --name "$EXP" --mode full --split dev --max_tokens 512 \
    --out_dir "$ROOT/results/formal/sft"
"$PY" - "$EXP" <<'PY'
import json
from pathlib import Path
import sys
exp = sys.argv[1]
summary = Path('results/formal/sft') / f'{exp}_full_dev.summary.json'
predictions = summary.with_name(summary.name.replace('.summary.json', '.jsonl'))
result = json.loads(summary.read_text())
rows = [json.loads(line) for line in predictions.read_text().splitlines()]
assert result['n'] == len(rows) == 644 and result['split'] == 'dev' and not result['thinking']
assert len({(r['example_id'], r['swap']) for r in rows}) == 644
for key in ('accuracy', 'consistency', 'verif_strict'):
    assert abs(sum(r[key] for r in rows) / len(rows) - result[key]) < 1e-10
completed = json.loads((Path('outputs') / exp / 'completed.json').read_text())
status = {'experiment': exp, 'hf_model': completed['hf_model'],
          'development_summary': str(summary.resolve()), 'n': result['n'],
          'accuracy': result['accuracy'], 'consistency': result['consistency'],
          'verif_strict': result['verif_strict'], 'test_used': False, 'max_new_tokens': 512,
          'status': 'sft_and_development_evaluation_complete'}
target = Path('outputs') / exp / 'evaluated.json'
temporary = target.with_suffix('.tmp')
temporary.write_text(json.dumps(status, indent=2) + '\n')
temporary.replace(target)
print(json.dumps(status, indent=2))
PY
