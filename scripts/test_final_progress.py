"""CPU checks for incomplete writes, portable paths and truthful progress states."""
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest

from report_final_progress import build_report, markdown, metric_progress, relative_path

NOW=dt.datetime(2026,10,31,18,0,tzinfo=dt.timezone.utc)


class FinalProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        (self.root/"experiments").mkdir()
        (self.root/"outputs/final_queue").mkdir(parents=True)
        self.manifest={"jobs":[
            {"id":"ipc_check_answer_s2","kind":"train","command":["python","scripts/run_final_rl.py",
             "--exp","ipc_check_answer_s2"]},
            {"id":"reuse_ipc_check_answer_s1","kind":"train","reused":True},
            {"id":"final_dev_base","kind":"eval","command":["python","scripts/run_final_eval.py",
             "--run","base","--split","dev"],
             "outputs":["results/final/evaluations/base_full_dev.summary.json"]}]}
        self.state={"started_at":"2026-10-31T17:00:00+00:00",
                    "updated_at":"2026-10-31T17:59:45+00:00","jobs":{
            "ipc_check_answer_s2":{"status":"running","started_at":"2026-10-31T17:30:00+00:00"},
            "reuse_ipc_check_answer_s1":{"status":"reused"},
            "final_dev_base":{"status":"pending"}}}
        self.save()

    def save(self):
        (self.root/"experiments/final_manifest.json").write_text(json.dumps(self.manifest))
        (self.root/"outputs/final_queue/state.json").write_text(json.dumps(self.state))

    def test_unfinished_metric_tail_does_not_erase_last_step(self):
        path=self.root/"metrics.jsonl"
        path.write_text('{"step":0,"data":{}}\n{"step":17,"data":{"perf/time_per_step":12}}\n{"step":18')
        result=metric_progress(path,NOW)
        self.assertEqual(result["step"],17)
        self.assertTrue(result["unfinished_tail"])
        self.assertEqual(result["invalid_records"],0)
        self.assertEqual(result["last_step_seconds"],12)

    def test_step_200_does_not_count_unfinished_training_as_complete(self):
        folder=self.root/"outputs/ipc_check_answer_s2";folder.mkdir()
        (folder/"metrics.jsonl").write_text('{"step":200,"data":{}}\n')
        before=(self.root/"outputs/final_queue/state.json").read_bytes()
        report=build_report(self.root,NOW)
        self.assertEqual(report["counts"]["new_training"]["completed"],0)
        self.assertEqual(report["counts"]["reused_training"]["completed"],1)
        self.assertEqual(report["controller"]["heartbeat_status"],"recent")
        self.assertEqual(report["queue_elapsed_seconds"],3600)
        self.assertIn("等保存/确认",markdown(report))
        self.assertEqual(before,(self.root/"outputs/final_queue/state.json").read_bytes())

    def test_incomplete_summary_not_complete_even_when_state_says_success(self):
        self.state["jobs"]["final_dev_base"]["status"]="succeeded";self.save()
        folder=self.root/"results/final/evaluations";folder.mkdir(parents=True)
        path=folder/"base_full_dev.summary.json"
        (folder/"base_full_dev.jsonl").write_text('{"example_id":"placeholder"}\n')
        path.write_text(json.dumps({"status":"complete","n":643,"complete_pair_coverage":True}))
        self.assertEqual(build_report(self.root,NOW)["counts"]["evaluation"]["completed"],0)
        path.write_text(json.dumps({"status":"complete","n":644,"complete_pair_coverage":True}))
        self.assertEqual(build_report(self.root,NOW)["counts"]["evaluation"]["completed"],1)

    def test_recovered_failure_remains_historical_and_stale_heartbeat_is_visible(self):
        self.state["updated_at"]="2026-10-31T17:30:00+00:00"
        self.state["jobs"]["final_dev_base"]={"status":"succeeded","history":[
            {"finished_at":"2026-10-31T17:20:00+00:00","reason":"exit=1; outputs_valid=False"}]}
        self.save()
        report=build_report(self.root,NOW)
        self.assertEqual(report["controller"]["heartbeat_status"],"stale")
        self.assertTrue(report["latest_errors"][0]["resolved"])
        self.assertIn("已恢复完成",markdown(report))

    def test_absolute_published_path_relocated_and_escape_rejected(self):
        old="/old/server/project/results/final/evaluations/base_full_dev.summary.json"
        self.assertEqual(relative_path(self.root,old),self.root/"results/final/evaluations/base_full_dev.summary.json")
        with self.assertRaisesRegex(ValueError,"escapes"):
            relative_path(self.root,"../outside.json")


if __name__=="__main__":
    unittest.main()
