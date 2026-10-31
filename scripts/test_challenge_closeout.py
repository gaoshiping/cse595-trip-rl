"""CPU checks for review propagation and challenge-result integrity auditing."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from analyze_challenge_closeout import ROOT, audit_prediction_file, summarize_subset
from closeout_challenge_review import build_review
from eval_challenge import summarize
from trip_common import build_items, score, well_formed


def review_notes_path():
    """Use the original experiment notes or the committed report snapshot."""
    candidates = (
        ROOT/"results/formal/closeout_d/source_review_notes.txt",
        ROOT/"reports/closeout/d/source_review_notes.txt",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Challenge review notes are required for this test. Expected "
        "results/formal/closeout_d/source_review_notes.txt or the committed "
        "reports/closeout/d/source_review_notes.txt. Restore the review notes "
        "from the experiment or repository snapshot; this validation cannot be skipped."
    )


class ChallengeCloseoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = [json.loads(s) for s in (ROOT/"data/challenge/challenge_v1.jsonl").read_text().splitlines()]
        by_id = {x["example_id"]:x for x in cls.data}
        cls.rows = []
        for item in build_items(cls.data,"full"):
            ex = by_id[item["example_id"]]
            i,j = ex["confl_pairs"][0]
            states = ex["gold_states"][f"{i}-{j}"]
            pred = {"plausible":item["gold_letter"],"conflict":[i+1,j+1],"state":(states["contra"] or states["nondefault"])[0]}
            row = score(item,ex,pred)
            row.update({k:ex.get(k) for k in ("variant","source_id","source_base_id","group_id","context_version")})
            row.update(example_id=ex["example_id"],swap=item["swap"],gold_letter=item["gold_letter"],
                       pred=pred,raw=json.dumps(pred),format_ok=well_formed(pred),truncated=False)
            cls.rows.append(row)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"base_challenge.jsonl"
        self.plan = {"name":"base","model":"test/model"}

    def write_fixture(self, rows):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        summary = summarize(self.rows)
        summary.update(name="base",model="test/model",status="complete",partial=False,n_inputs=720,
                       corpus_sha256="test-corpus",max_tokens=512,greedy=True,
                       predictions_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.path.with_name(self.path.stem+".summary.json").write_text(json.dumps(summary))

    def test_complete_outputs_rescore_and_summary_match(self):
        self.write_fixture(self.rows)
        rows, summary = audit_prediction_file(self.path,self.plan,"test-corpus",self.data)
        self.assertEqual(len(rows),720)
        result = summarize_subset(rows)
        for key in ("context_contrasts","paired_perturbations"):
            self.assertEqual(result[key],summary[key])

    def test_missing_display_order_rejected_even_if_file_hash_matches(self):
        self.write_fixture(self.rows[:-1])
        with self.assertRaisesRegex(ValueError,"exactly one prediction"):
            audit_prediction_file(self.path,self.plan,"test-corpus",self.data)

    def test_raw_and_stored_parse_disagreement_is_rejected(self):
        rows = [dict(r) for r in self.rows]
        rows[0]["raw"] = '{}'
        self.write_fixture(rows)
        with self.assertRaisesRegex(ValueError,"Stored parse"):
            audit_prediction_file(self.path,self.plan,"test-corpus",self.data)

    def test_review_has_all_items_and_propagates_flags_to_both_variants(self):
        rows, notes = build_review(ROOT/"data/challenge/challenge_v1.jsonl",review_notes_path())
        self.assertEqual(len(rows),360)
        self.assertEqual(sum(r["flagged"] for r in rows),111)
        self.assertEqual(sum(r["label_ambiguity"] for r in rows),96)
        for source,(flags,note) in notes.items():
            related = [r for r in rows if r["source_id"]==source]
            self.assertEqual(len(related),3)
            self.assertTrue(all(r["flagged"] == bool(flags) for r in related))
            self.assertTrue(all(note in r["source_semantic_review_zh"] for r in related))
        self.assertTrue(all(r["human_review_status"]=="pending" for r in rows))

    def test_zero_original_correct_has_no_defined_retention(self):
        rows = [dict(r,accuracy=0,consistency=0,verif_strict=0) for r in self.rows]
        values = summarize_subset(rows)["paired_perturbations"]["paraphrase"]["verif_strict"]
        self.assertEqual(values["original_correct_denominator"],0)
        self.assertIsNone(values["retained_given_original_correct"])


if __name__ == "__main__":
    unittest.main()
