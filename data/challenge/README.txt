TRIP Edited-Story Challenge Corpus (v1)
=======================================

Overview
--------
This directory contains the 360 edited story pairs (720 inputs across both A/B
presentation orders) evaluated in Section 5.5 and Appendix B of the paper.
All examples are derived from the TRIP development split or authored without
accessing the TRIP test split.

Composition
-----------
- 100 original TRIP development pairs (covering 54 distinct base stories).
- 100 paraphrased pairs: local lexical/syntactic rewrites preserving entities,
  sentence count, and physical state annotations.
- 100 inserted-sentence pairs: one unrelated background event inserted at a
  rotating interior position, with conflict and state indices shifted accordingly.
- 60 changed-ending pairs (30 two-ending groups across 9 physical attributes):
  both versions share the differing early event, while changing the shared ending
  flips which story is plausible and which state is required. Conflicts occur at
  sentences 2 and 4 in a 5-sentence layout.

Files
-----
- challenge_v1.jsonl      Frozen corpus (360 story pairs with provenance and gold states).
- manifest.json           Counts, source Dev IDs, version metadata, and SHA-256 hash.
- contrast_templates.json Templates used to generate the 30 changed-ending groups.
- human_review.tsv        Review worksheet generated alongside the corpus.

Verification & Evaluation
-------------------------
Verify corpus integrity and gold-label consistency (CPU only):
  python scripts/eval_challenge.py --model Qwen/Qwen3.5-2B --name dry_check --dry_run
  python scripts/validate_challenge.py --out /tmp/challenge_validation.json

Rebuild corpus into a separate directory (does not overwrite challenge_v1.jsonl):
  python scripts/build_challenge.py --out /tmp/challenge_rebuild

Evaluate a model checkpoint (vLLM, greedy decoding, 512 max tokens):
  python scripts/eval_challenge.py --model Qwen/Qwen3.5-2B --name base --out_dir results/final/challenge_eval
