"""Validate SFT artifacts and choose train/evaluate/done without losing old attempts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def valid_hf(directory):
    """Check the model structure, metadata, and every referenced weight shard."""
    config = read_json(directory / 'config.json')
    if not config or config.get('architectures') != ['Qwen3_5ForConditionalGeneration']:
        return False
    for name in ('tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
        if not (directory / name).is_file():
            return False
    index = read_json(directory / 'model.safetensors.index.json')
    if index and index.get('weight_map'):
        files = {directory / name for name in index['weight_map'].values()}
    else:
        files = {directory / 'model.safetensors'}
    return bool(files) and all(p.is_file() and p.stat().st_size > 64 for p in files)


def valid_evaluation(out, summary, predictions, checkpoint):
    marker, result = read_json(out / 'evaluated.json'), read_json(summary)
    if not marker or not result:
        return False
    if (marker.get('status') != 'sft_and_development_evaluation_complete' or marker.get('n') != 644
            or marker.get('max_new_tokens') != 512):
        return False
    if Path(marker.get('hf_model', '')).resolve() != checkpoint.resolve():
        return False
    if result.get('n') != 644 or result.get('split') != 'dev' or result.get('mode') != 'full' or result.get('thinking'):
        return False
    if Path(result.get('model', '')).resolve() != checkpoint.resolve():
        return False
    try:
        rows = [json.loads(line) for line in predictions.read_text().splitlines()]
        if len(rows) != 644 or len({(r['example_id'], r['swap']) for r in rows}) != 644:
            return False
        for key in ('accuracy', 'consistency', 'verif_strict'):
            if not math.isclose(sum(r[key] for r in rows) / len(rows), result[key], abs_tol=1e-10):
                return False
            if not math.isclose(marker[key], result[key], abs_tol=1e-10):
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def choose_action(args, root=ROOT):
    """Reuse matching completed work; archive incomplete attempts before retrying.

    This is run-level recovery, not optimizer-state resume. A training retry starts
    again from the requested base model, seed, and configuration.
    """
    expected = vars(args).copy()
    expected['data_dir'] = str(Path(args.data_dir).resolve())
    if args.smoke:
        expected.update(epochs=1, batch_size=1, grad_accum=2, max_steps=2)
    out = root / 'outputs' / args.exp
    checkpoint_root = root / 'checkpoints' / args.exp
    checkpoint = checkpoint_root / 'hf_model'
    summary = root / 'results/formal/sft' / f'{args.exp}_full_dev.summary.json'
    predictions = summary.with_name(summary.name.replace('.summary.json', '.jsonl'))
    manifest = read_json(out / 'run_manifest.json')
    if manifest:
        recorded = manifest.get('args', {}).copy()
        if recorded.get('data_dir'):
            recorded['data_dir'] = str(Path(recorded['data_dir']).resolve())
        for key, value in expected.items():
            if key == 'overwrite_incomplete':
                continue
            if recorded.get(key) != value:
                raise ValueError(f'Existing {args.exp} has different {key}: {recorded.get(key)!r} vs {value!r}. Use a new experiment name.')
    completed = read_json(out / 'completed.json')
    planned = manifest.get('optimizer_steps_planned') if manifest else None
    # A completion marker alone is insufficient: weights and the recorded step
    # count must also match the run configuration.
    trained = bool(manifest and completed and planned and completed.get('steps') == planned
                   and completed.get('experiment') == args.exp and valid_hf(checkpoint)
                   and Path(completed.get('hf_model', '')).resolve() == checkpoint.resolve())
    if trained and valid_evaluation(out, summary, predictions, checkpoint):
        return 'done'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    archive_name = f'{args.exp}_{stamp}'
    # Rename within the repository to preserve logs and partial weights. Never
    # silently overwrite evidence from an interrupted attempt.
    if not trained and (out.exists() or checkpoint_root.exists()):
        archived = {}
        for current, bucket in ((out, 'outputs'), (checkpoint_root, 'checkpoints')):
            if current.exists():
                target = root / bucket / 'failures' / archive_name
                target.parent.mkdir(parents=True, exist_ok=True)
                current.rename(target)
                archived[bucket] = str(target)
        record = root / 'outputs/failures' / archive_name
        record.mkdir(parents=True, exist_ok=True)
        (record / 'retry_archive.json').write_text(json.dumps({'reason': 'incomplete_or_invalid_training_artifacts',
            'requested_configuration': expected, 'archived': archived}, indent=2) + '\n')
        print(f'Archived incomplete SFT attempt: {archive_name}', file=sys.stderr)
    # Preserve old or partially written generation outputs before a new evaluation.
    stale = [summary, predictions, out / 'evaluated.json']
    existing = [path for path in stale if path.exists()]
    if existing:
        target = root / 'results/formal/sft/failures' / archive_name
        target.mkdir(parents=True, exist_ok=True)
        for path in existing:
            path.rename(target / path.name)
        print(f'Archived incomplete development evaluation: {target}', file=sys.stderr)
    return 'evaluate' if trained else 'train'


def parser():
    # Keep these defaults aligned with run_sft.py; the recovery check compares them.
    p = argparse.ArgumentParser()
    p.add_argument('--exp', required=True)
    p.add_argument('--model', default='Qwen/Qwen3.5-2B')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data/sft')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--save-rule', choices=['final', 'best-dev-nll'], default='final')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--overwrite-incomplete', action='store_true')
    return p


if __name__ == '__main__':
    print(choose_action(parser().parse_args()))
