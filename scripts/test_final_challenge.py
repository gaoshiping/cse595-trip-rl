"""CPU checks for the final comparison's cohort and missing-data treatment."""
import json
from pathlib import Path
import tempfile
import unittest

from analyze_final_challenge import expected_evaluations, grouped_rows, registry, repeat_stats, write_paper_outputs


class FinalChallengeTests(unittest.TestCase):
    def manifest(self, entries):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        path=Path(temp.name)/"manifest.json"
        path.write_text(json.dumps({"jobs":[{"id":r["name"],"command":["python","scripts/eval_challenge.py",
            "--name",r["name"],"--model","model/"+r["name"]]} for r in entries]}))
        return path

    def test_final_cohort_has_six_methods_and_no_old_rl(self):
        result=expected_evaluations(self.manifest(registry()))
        self.assertEqual(len(result),16)
        self.assertEqual({r["name"] for r in result if r["method"]=="sft"},
                         {"formal_sft_s1","formal_sft_s2","formal_sft_s3"})
        self.assertTrue(all(r["name"].startswith("ipc_check_") for r in result
                            if r["method"] not in ("base","sft")))

    def test_old_rl_and_missing_planned_seed_are_rejected(self):
        entries=registry();entries[1]=dict(entries[1],name="answer_s1")
        with self.assertRaisesRegex(ValueError,"Unexpected challenge"):
            expected_evaluations(self.manifest(entries))
        with self.assertRaisesRegex(ValueError,"all 16"):
            expected_evaluations(self.manifest(registry()[:-1]))

    def test_pending_values_are_missing_and_tables_are_explicit(self):
        variants,contexts,retention=grouped_rows([])
        self.assertTrue(all(r["verif_strict_mean"] is None and r["status"]=="pending" for r in variants))
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        out=Path(temp.name)
        write_paper_outputs(out,variants,contexts,retention,0)
        text=(out/"d_results.tex").read_text()
        self.assertIn("0/16 complete",text)
        self.assertIn("0/3 & --",text)
        self.assertIn("provisional",(out/"d_findings.tex").read_text())

    def test_undefined_retention_excluded_with_explicit_count(self):
        values=repeat_stats([None,0.25,0.75])
        self.assertEqual(values["n_defined"],2)
        self.assertEqual(values["mean"],0.5)
        self.assertIsNone(repeat_stats([None,None])["mean"])


if __name__=="__main__":
    unittest.main()
