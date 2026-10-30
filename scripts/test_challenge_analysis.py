"""Exercise partial-result aggregation with synthetic fixtures, never model outputs."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from analyze_challenge_results import (
    ROOT, METRICS, VARIANTS, aggregate, chinese_report, expected_evaluations,
    validate_summary,
)


def fixture(name, value=.5):
    by_variant={}
    for kind,n in VARIANTS.items():
        by_variant[kind]={"n_inputs":n,"n_pairs":n//2}
        for metric in METRICS+["format_ok","accuracy_both_orders","verif_strict_both_orders"]:
            by_variant[kind][metric]=value
    contexts={"n_groups":30,"n_group_order_units":60}
    for metric in METRICS:
        for suffix in ("both_versions","both_versions_both_orders"):
            contexts[f"{metric}_{suffix}"]=value
    paired={}
    for kind in ("paraphrase","distractor"):
        paired[kind]={"n_paired_inputs":200}
        for metric in METRICS:
            paired[kind][metric]={"change":0,"both_correct":value,
                                  "retained_given_original_correct":1 if value else None,
                                  "original_correct_denominator":int(200*value)}
    return {"name":name,"model":f"model/{name}","status":"complete","n_inputs":720,
            "partial":False,"corpus_sha256":"frozen","max_tokens":512,"greedy":True,
            "by_variant":by_variant,"context_contrasts":contexts,"paired_perturbations":paired}


class ChallengeAggregationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.expected={name:{"method":"base" if name=="base" else "answer","model":f"model/{name}"}
                       for name in ("base","answer_s1","answer_s2","answer_s3")}

    def write(self,name,value=.5,**changes):
        s=fixture(name,value);s.update(changes)
        (self.root/f"{name}_challenge.summary.json").write_text(json.dumps(s))

    def test_pending_is_null_not_zero(self):
        report=aggregate(self.root,self.expected,"frozen")
        self.assertEqual(report["status"],"pending")
        self.assertEqual(report["completed_runs"],0)
        self.assertTrue(all(r["mean"] is None and r["sd"] is None for r in report["variants"]))
        self.assertIn("等待完整有效结果",chinese_report(report))

    def test_two_repeats_use_sample_sd_and_remain_partial(self):
        self.write("answer_s1",.8);self.write("answer_s2",.6)
        report=aggregate(self.root,self.expected,"frozen")
        r=next(r for r in report["variants"] if r["method"]=="answer" and r["variant"]=="original" and r["metric"]=="accuracy")
        self.assertAlmostEqual(r["mean"],70)
        self.assertAlmostEqual(r["sd"],math.sqrt(200))
        self.assertEqual((r["n_completed"],r["n_expected"],r["status"]),(2,3,"partial"))
        self.assertEqual(report["completed_runs"],2)

    def test_real_zero_is_not_pending_and_zero_denominator_is_undefined(self):
        self.write("answer_s1",0)
        report=aggregate(self.root,self.expected,"frozen")
        r=next(r for r in report["variants"] if r["method"]=="answer")
        self.assertEqual(r["mean"],0)
        self.assertIsNone(r["sd"])
        conditional=next(r for r in report["perturbation_retention"] if r["method"]=="answer" and r["measure"]=="retained_given_original_correct")
        self.assertIsNone(conditional["mean"])
        self.assertEqual(conditional["n_values"],0)
        self.assertIn("未定义（原题正确数为 0）",chinese_report(report))

    def test_invalid_fullness_hash_and_decoding_are_excluded(self):
        for change in ({"partial":True},{"n_inputs":16},{"corpus_sha256":"other"},{"max_tokens":768}):
            self.write("answer_s1",**change)
            report=aggregate(self.root,self.expected,"frozen")
            self.assertEqual(report["invalid_runs"],1)
            self.assertEqual(report["completed_runs"],0)
            self.assertEqual(report["status"],"pending")

    def test_only_all_expected_valid_runs_mark_complete(self):
        for name in self.expected:self.write(name)
        self.write("unplanned")
        report=aggregate(self.root,self.expected,"frozen")
        self.assertEqual(report["status"],"complete")
        self.assertEqual(report["completed_runs"],4)
        self.assertEqual(len(report["unexpected_summaries_excluded"]),1)

    def test_relative_checkpoint_matches_current_repository_absolute_path(self):
        summary=fixture("answer_s1")
        summary["model"]=str(ROOT/"checkpoints/demo/hf_step200")
        planned={"model":"checkpoints/demo/hf_step200"}
        validate_summary(summary,"answer_s1",planned,"frozen")
        summary["model"]="/another/repository/checkpoints/demo/hf_step200"
        with self.assertRaisesRegex(ValueError,"planned checkpoint"):
            validate_summary(summary,"answer_s1",planned,"frozen")

    def test_manifest_accepts_portable_python_command(self):
        path=self.root/"manifest.json"
        path.write_text(json.dumps({"jobs":[{
            "id":"challenge_base", "command":["python","scripts/eval_challenge.py",
                "--model","Qwen/Qwen3.5-2B","--name","base"]}]}))
        expected=expected_evaluations(path)
        self.assertEqual(expected["base"]["model"],"Qwen/Qwen3.5-2B")
        self.assertEqual(expected["base"]["method"],"base")


if __name__=="__main__":
    unittest.main()
