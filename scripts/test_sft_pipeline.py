"""Focused checks for gold supervision, masking, padding, and causal alignment."""
import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch

from prep_sft_data import encode_example
from run_sft import collate_rows, completion_loss
from trip_common import score
from trip_data import ROOT, load


class SFTChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        cls.rows = [json.loads(line) for line in (Path(ROOT) / "data/sft/train.jsonl").read_text().splitlines()]

    def test_gold_targets_and_both_orders(self):
        examples = {ex["example_id"]: ex for ex in load("train")}
        seen = {}
        for row in self.rows:
            result = score(row, examples[row["example_id"]], row["target_obj"])
            self.assertTrue(all(result[k] == 1 for k in ("accuracy", "consistency", "verif_strict")))
            state = row["target_obj"]["state"]
            self.assertNotEqual(state["after_i"], state["needed_by_j"])
            self.assertIsNotNone(state["after_i"])
            self.assertIsNotNone(state["needed_by_j"])
            seen.setdefault(row["example_id"], []).append(row["swap"])
        self.assertTrue(all(sorted(v) == [0, 1] for v in seen.values()))

    def test_prompt_mask_end_token_and_roundtrip(self):
        for row in self.rows[:8]:
            encoded = encode_example(self.tokenizer, row["prompt"], row["target"])
            self.assertEqual(encoded["input_ids"], row["input_ids"])
            n = row["prompt_tokens"]
            self.assertTrue(all(v == -100 for v in row["labels"][:n]))
            self.assertEqual(row["labels"][n:], row["input_ids"][n:])
            self.assertIn(self.tokenizer.eos_token_id, row["labels"][n:])
            response = self.tokenizer.decode(row["input_ids"][n:], skip_special_tokens=True)
            self.assertEqual(json.loads(response), row["target_obj"])

    def test_padding_never_supervised(self):
        selected = sorted(self.rows, key=lambda r: len(r["input_ids"]))
        short, long = selected[0], selected[-1]
        batch = collate_rows([short, long], self.tokenizer.pad_token_id)
        n = len(short["input_ids"])
        self.assertTrue(batch["labels"][0, n:].eq(-100).all())
        self.assertTrue(batch["attention_mask"][0, n:].eq(0).all())
        self.assertTrue(batch["input_ids"][0, n:].eq(self.tokenizer.pad_token_id).all())

    def test_sliced_logits_match_full_causal_loss(self):
        torch.manual_seed(123)
        full_logits = torch.randn(2, 7, 11, requires_grad=True)
        rows = [dict(input_ids=[1, 2, 3, 4, 5], labels=[-100, -100, -100, 4, 5], prompt_tokens=3),
                dict(input_ids=[2, 3, 4, 5, 6, 7, 8], labels=[-100, -100, -100, -100, 6, 7, 8], prompt_tokens=4)]
        batch = collate_rows(rows, 0)
        class Model:
            def __call__(self, **kwargs):
                return SimpleNamespace(logits=full_logits[:, -kwargs["logits_to_keep"]:, :])
        actual, tokens = completion_loss(Model(), batch)
        expected = torch.nn.functional.cross_entropy(full_logits[:, :-1].reshape(-1, 11),
                                                     batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
        self.assertEqual(tokens, 5)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))
        actual.backward()
        self.assertTrue(full_logits.grad[:, :2].eq(0).all())

    def test_rejects_empty_supervision(self):
        with self.assertRaises(ValueError):
            collate_rows([dict(input_ids=[1, 2], labels=[-100, -100], prompt_tokens=2)], 0)


if __name__ == "__main__":
    unittest.main()
