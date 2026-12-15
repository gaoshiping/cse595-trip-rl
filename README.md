# Correct Answers and Their Explanations: Reward Design, Retention, and Robustness on TRIP

**CSE 595 (Natural Language Processing) Final Project — Group 2, University of Michigan**  
Annie Huang, Chengxuan Chen, Harry Jieliang Liuson, Shiping Gao

Paper: [`final_paper/main.pdf`](final_paper/main.pdf) (LaTeX source in [`final_paper/`](final_paper/))

---

## Overview

Does rewarding a language model for choosing the right answer also teach it to explain *why* the other option fails? And if a model already knows how to produce structured explanations from supervised fine-tuning (SFT), what happens to those explanations during subsequent reinforcement learning?

We study these questions on the Cloze split of **Tiered Reasoning for Intuitive Physics (TRIP)** ([Storks et al., 2021](https://aclanthology.org/2021.findings-emnlp.151/)). Given two short stories (Story A and Story B), one of which is physically implausible, the model outputs a single JSON object containing:
1. **`plausible`**: which story is physically plausible (`"A"` or `"B"`),
2. **`conflict`**: the 1-indexed conflicting sentence pair `[i, j]` in the implausible story, and
3. **`state`**: the entity, physical attribute, state `after_i`, and state `needed_by_j`.

Each prediction is evaluated by three nested binary checks over all inputs in both presentation orders (A/B and B/A):
- **$A$ (Choice accuracy)**: `plausible` matches the gold story.
- **$C$ (Conflict accuracy)**: $A = 1$ and `conflict` matches an annotated conflict sentence pair.
- **$V$ (Full-explanation accuracy)**: $C = 1$ and `state` matches TRIP's physical-state annotation for that pair.

Using `Qwen/Qwen3.5-2B` (text-only, thinking disabled), we train GRPO policies under three rewards—**Answer RL** ($A + 0.1F$), **Answer + Conflict RL** ($A + 0.1F + 0.5C$), and **Full Explanation RL** ($A + 0.1F + 0.5C + 0.5V$)—starting either from the base checkpoint or from 3-epoch SFT checkpoints, with 3 seeds per trained condition. We further evaluate robustness on 360 edited story pairs (paraphrases, inserted irrelevant sentences, and changed endings that flip the answer) and audit all $V$-passing Test outputs with an independent LLM judge (`GPT-OSS-120B`).

### Main Test Results (702 inputs = 351 pairs × 2 orders)

| Method | $A$ (%) | $C$ (%) | $V$ (%) | Avg. (%) |
|---|---:|---:|---:|---:|
| Base (zero-shot) | 50.14 | 17.09 | 1.28 | 22.84 |
| Base (4-shot) | 50.00 | 26.64 | 2.71 | 26.45 |
| Qwen3.5-9B (zero-shot) | 68.66 | 51.00 | 19.37 | 46.34 |
| Base + Answer RL | 86.09 ± 4.85 | 20.13 ± 15.74 | 0.00 ± 0.00 | 35.41 ± 3.96 |
| Base + Answer + Conflict RL | 80.15 ± 5.67 | 61.16 ± 6.17 | 2.42 ± 3.83 | 47.91 ± 4.94 |
| Base + Full Explanation RL | 68.38 ± 19.05 | 48.43 ± 21.26 | 21.70 ± 13.74 | 46.17 ± 17.92 |
| SFT | 89.89 ± 0.93 | 73.22 ± 0.28 | 50.09 ± 1.57 | 71.07 ± 0.71 |
| SFT + Answer RL | 88.41 ± 4.49 | 71.13 ± 3.53 | 47.53 ± 1.58 | 69.03 ± 3.03 |
| SFT + Answer + Conflict RL | 90.46 ± 2.43 | 75.45 ± 2.92 | 47.96 ± 2.32 | 71.29 ± 2.34 |
| SFT + Full Explanation RL | 89.46 ± 3.77 | 75.83 ± 4.27 | 50.33 ± 2.10 | 71.87 ± 3.28 |

Trained conditions report mean ± sample SD across 3 seeds (`step 200` for RL, `epoch 3` for SFT).

---

## Repository Structure

```text
├── data/
│   └── challenge/                   # Frozen 360-pair edited-story benchmark & templates
├── experiments/                     # Protocol configs, few-shot prompts, and reward grids
├── final_paper/                     # Compiled PDF (main.pdf) and ACL LaTeX sources
├── results/
│   ├── final/
│   │   ├── evaluations/             # Saved Dev (644) & Test (702) predictions for all runs
│   │   └── challenge_eval/          # Edited-story predictions for Base & Base + RL runs
│   ├── paper_expansion/
│   │   ├── baselines/               # 4-shot and Qwen3.5-9B Dev & Test predictions
│   │   ├── challenge/               # Edited-story predictions for SFT & SFT + RL runs
│   │   ├── judge*_verdicts.jsonl    # GPT-OSS-120B verdicts on all V-passing outputs
│   │   └── training_trajectories.csv# Dev trajectories recorded every 25 GRPO updates
│   ├── challenge_review/            # Item-level review flags & sensitivity masks (Appendix B)
│   ├── reward_weights/              # Saved-rollout reward reweighting audit (Appendix E)
│   ├── select/evaluations/          # Supplementary: Dev-selected RL checkpoint evaluations
│   └── sweep/evaluations/           # Supplementary: 10/25/50% SFT data-fraction evaluations
├── scripts/
│   ├── download_data.py             # Download & SHA-256 verify original TRIP dataset
│   ├── trip_data.py                 # Load TRIP Cloze splits and extract gold state records
│   ├── trip_common.py               # Prompt templates, JSON parser, and A/C/V scorer
│   ├── verl_reward_trip.py          # GRPO reward functions (answer, answer_conflict, tiered)
│   ├── weighted_reward_trip.py      # Parameterized reward for coefficient sensitivity
│   ├── prep_rl_data.py              # Build verl parquet files (1,598 train / 644 dev prompts)
│   ├── prep_sft_data.py             # Build 858 response-masked SFT examples from 429 pairs
│   ├── run_sft.py                   # Response-only SFT trainer (bfloat16, frozen vision tower)
│   ├── run_sft_formal.sh            # SFT wrapper with retry handling & Dev evaluation
│   ├── run_grpo.sh                  # Core verl GRPO launcher
│   ├── run_formal_rl.sh             # Matched 200-step GRPO launcher + FSDP->HF export
│   ├── run_eval.py                  # Standalone vLLM / HF greedy evaluator for Dev & Test
│   ├── run_expansion_baseline.py    # 4-shot and Qwen3.5-9B baseline evaluator
│   ├── build_challenge.py           # Deterministic builder for the 360 edited story pairs
│   ├── validate_challenge.py        # Provenance and oracle/constant-guess checks for challenge set
│   ├── eval_challenge.py            # Evaluator for the 720-input edited-story benchmark
│   ├── judge_final_outputs.py       # Method-blind LLM judge runner
│   ├── audit_weight_signals.py      # Reweight saved GRPO rollouts across 7 coefficient sets
│   ├── reproduce_paper.py           # Recompute all paper tables & figures from saved outputs (CPU)
│   ├── run_select_rl.py             # Supplementary: SFT + RL with Dev checkpoint selection
│   ├── run_sft_sweep.py             # Supplementary: SFT data-fraction sweep (10/25/50%) + RL
│   ├── patches/                     # Qwen3.5 / verl 0.9 compatibility & Ray ZMQ IPC isolation
│   └── test_*.py                    # Unit tests for rewards, SFT masking, IPC isolation, challenge
├── requirements.txt                 # Lightweight CPU dependencies for data prep & reproduction
└── environment-tested.txt           # Tested GPU package versions (PyTorch, vLLM, verl, Ray)
```

---

## Quick Start: Reproducing All Paper Tables & Figures (CPU Only)

No GPU is required to verify the dataset, run the unit tests, re-score every saved prediction from raw model text, and regenerate all LaTeX tables and PDF figures in `final_paper/`.

### 1. Install CPU dependencies and download TRIP

Requires Python 3.10+ (tested with Python 3.12):

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
```

`download_data.py` fetches `www_2s_new.json` (~39 MB) from the official TRIP repository (`sled-group/Verifiable-Coherent-NLU`) and verifies its SHA-256 digest (`de385806...ddb297b`).

### 2. Run integrity checks and unit tests

```bash
python scripts/validate_challenge.py --out /tmp/challenge_validation.json
PYTHONPATH=.:scripts python -m unittest \
  scripts/test_formal_rewards.py scripts/test_ipc_namespace.py \
  scripts/test_challenge_portability.py scripts/test_challenge_recovery.py \
  scripts/test_sft_retry.py
```

### 3. Recompute all paper tables and figures from saved predictions

```bash
python scripts/reproduce_paper.py
```

`reproduce_paper.py` loads all 22 trained/base endpoints, the 4-shot and 9B baselines, the 22 edited-story evaluations, and the 4,798 LLM judge verdicts, verifies every stored prediction hash and raw-text score, and regenerates the `.tex` tables and `.pdf` plots in `final_paper/frozen/` and `final_paper/generated/`.

To recompile the PDF afterward, run `pdflatex` + `bibtex` (or `tectonic main.tex`) inside `final_paper/`.

---

## Training and Evaluating From Scratch (GPU)

### GPU Environment

Full package versions used for our runs are listed in [`environment-tested.txt`](environment-tested.txt) (`Python 3.12`, `torch 2.13.0`, `transformers 5.15.1`, `vllm 0.28.0`, `verl 0.9.0`, `ray 2.58.0`, `flash-linear-attention 0.5.2`). Because `verl 0.9.0` predates an internal attribute rename in `transformers 5.15`'s Qwen3.5 modeling file and can collide on ZMQ weight-transfer sockets when multiple independent Ray jobs share a machine, `scripts/patches/sitecustomize.py` applies lightweight import hooks automatically whenever `scripts/patches` is on `PYTHONPATH` (handled by all training entrypoints).

Activate your GPU environment and source `scripts/env.sh`:

```bash
source scripts/env.sh
```

### 1. Prepare RL and SFT Data

```bash
python scripts/download_data.py
python scripts/prep_rl_data.py
python scripts/prep_sft_data.py
```

- `prep_rl_data.py` writes `data/rl/train.parquet` (1,598 prompts = 799 pairs × 2 orders) and `data/rl/dev.parquet` (644 prompts = 322 pairs × 2 orders).
- `prep_sft_data.py` filters the 799 training pairs for conflicts with explicit bilateral non-location state annotations (retaining 429 pairs = 858 prompts) and writes tokenized, prompt-masked targets to `data/sft/train.jsonl` and `data/sft/dev.jsonl`.

### 2. RL From the Base Model (Section 5.2)

Each standard RL run uses 2 GPUs (e.g., 2 × NVIDIA A40 48 GB), 200 GRPO updates, 32 prompts per update, 8 rollouts per prompt, learning rate `1e-6`, and KL coefficient `0.001`:

```bash
# Quick 2-step smoke check
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp smoke_check --mode answer --seed 1 --smoke

# Full 200-step runs (modes: answer, answer_conflict, tiered; seeds: 1, 2, 3)
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp base_answer_s${seed}   --mode answer          --seed ${seed}
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp base_conflict_s${seed} --mode answer_conflict --seed ${seed}
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp base_tiered_s${seed}   --mode tiered          --seed ${seed}
done
```

At step 200, `run_formal_rl.sh` merges the FSDP shards into a standalone Hugging Face checkpoint at `checkpoints/<exp>/hf_step200`.

### 3. Supervised Explanation Training and RL After SFT (Section 5.3)

SFT runs on 1 GPU for 3 epochs (162 updates, batch size 1 × grad accum 16, learning rate `2e-5`, vision parameters frozen):

```bash
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_sft_formal.sh supp_sft_s${seed} --seed ${seed} --epochs 3 --lr 2e-5
done
```

Continue from each SFT checkpoint (which also serves as the KL reference policy) under the three RL rewards:

```bash
for seed in 1 2 3; do
  SFT_CKPT="$PWD/checkpoints/supp_sft_s${seed}/hf_model"
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp supp_sft_answer_s${seed}   --mode answer          --seed ${seed} --model "$SFT_CKPT"
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp supp_sft_conflict_s${seed} --mode answer_conflict --seed ${seed} --model "$SFT_CKPT"
  CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh --exp supp_sft_tiered_s${seed}   --mode tiered          --seed ${seed} --model "$SFT_CKPT"
done
```

### 4. Evaluation (Dev, Test, Baselines, Edited Stories, and LLM Judge)

```bash
# Evaluate any checkpoint on TRIP Dev or Test (greedy, 512 max tokens, thinking disabled)
python scripts/run_eval.py --model Qwen/Qwen3.5-2B --name base --split test --mode full --max_tokens 512 --out_dir results/final/evaluations
python scripts/run_eval.py --model checkpoints/supp_sft_s1/hf_model --name supp_sft_s1 --split test --mode full --max_tokens 512 --out_dir results/final/evaluations

# Evaluate 4-shot and Qwen3.5-9B zero-shot baselines
python scripts/run_expansion_baseline.py --variant fewshot
python scripts/run_expansion_baseline.py --variant larger

# Evaluate on the 360-pair (720-input) edited-story challenge set
python scripts/eval_challenge.py --model checkpoints/supp_sft_s1/hf_model --name supp_sft_s1 --out_dir results/paper_expansion/challenge

# Optional: run method-blind LLM judge on V-passing outputs (requires an OpenAI-compatible endpoint)
export JUDGE_API_URL="https://your-endpoint/v1"
export JUDGE_API_KEY="your-api-key"
python scripts/judge_final_outputs.py --calibrate
python scripts/judge_final_outputs.py --batch judge --workers 8
```

---

## Supplementary Post-Paper Scripts

Two follow-up experiments explored after freezing the paper manuscript are also included:

1. **Dev Checkpoint Selection for SFT + RL (`scripts/run_select_rl.py`)**  
   Saves checkpoints every 50 GRPO updates (`50, 100, 150, 200`), selects the best step on Dev according to the metric targeted by each reward ($A$ for Answer RL, $C$ for Answer + Conflict RL, $V$ for Full Explanation RL), and evaluates the selected checkpoint on Dev and Test (saved outputs in `results/select/evaluations/`):
   ```bash
   python scripts/run_select_rl.py --method full --seed 1 --scratch-root ./scratch_sel --gpus 1 --offload --low-mem
   ```

2. **SFT Data-Fraction Sweep (`scripts/run_sft_sweep.py`)**  
   Trains SFT on nested `10%`, `25%`, and `50%` story-pair subsets of the 858 SFT examples, followed by 200 updates of Full Explanation RL (saved SFT subset evaluations in `results/sweep/evaluations/`):
   ```bash
   python scripts/run_sft_sweep.py --frac 25 --seed 1 --scratch-root ./scratch_sel --gpus 1 --offload --low-mem
   ```

---

## Division of Work

- **Annie Huang**: Training-dynamics analysis, learning curves, error breakdown, and LLM output review.
- **Chengxuan Chen**: Reward design, three-reward GRPO comparisons, and main results tables.
- **Harry Jieliang Liuson**: SFT data construction and training, SFT + RL continuation runs, and paired transition analysis.
- **Shiping Gao**: Edited-story challenge benchmark construction, evaluation, and sensitivity analysis.
