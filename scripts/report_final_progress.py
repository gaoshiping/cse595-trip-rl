#!/usr/bin/env python3
"""Read final-queue metadata and write a student-facing progress snapshot.

No models are loaded, no subprocesses are started, and no training or queue
state is changed. Run again to refresh; this script is not a background watcher.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import tempfile

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
STATUS_ZH = {"pending": "等待", "running": "运行中", "succeeded": "已完成",
             "reused": "复用完成", "failed": "失败", "blocked": "前置任务失败",
             "unknown": "未记录"}
METHOD_ZH = {"answer": "答案奖励", "conflict": "答案＋冲突奖励",
             "tiered": "完整解释奖励", "sft": "解释监督训练",
             "sft_answer": "监督训练后继续答案奖励"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ERROR_LINE = re.compile(
    r"(?:[A-Za-z_][\w.]*(?:Error|Exception):|OutOfMemoryError|CUDA out of memory|"
    r"Traceback \(most recent call last\)|NCCL.*(?:error|failed))", re.I)


def parse_time(value):
    """Return UTC-aware time, or None for absent/unparseable metadata."""
    if not isinstance(value, str):
        return None
    try:
        result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.replace(tzinfo=dt.timezone.utc) if result.tzinfo is None else result.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def seconds_since(now, value):
    parsed = parse_time(value)
    return max(0.0, (now-parsed).total_seconds()) if parsed else None


def read_json(path):
    """Distinguish absent files from a temporarily incomplete/broken JSON file."""
    try:
        return json.loads(path.read_text()), None
    except FileNotFoundError:
        return None, "文件尚不存在"
    except (OSError, ValueError) as error:
        return None, f"读取失败：{error}"


def relative_path(root, value):
    """Relocate published absolute paths without reading another checkout."""
    path = Path(value)
    if not path.is_absolute():
        candidate = root/path
    elif path.is_relative_to(root):
        candidate = path
    else:
        offsets = [i for i,part in enumerate(path.parts) if part in ("outputs", "results", "experiments")]
        if not offsets:
            raise ValueError(f"Path is outside the selected project: {path}")
        candidate = root/Path(*path.parts[offsets[-1]:])
    if not candidate.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes the selected project: {candidate}")
    return candidate


def metric_progress(path, now, total_steps=200):
    """Parse valid completed metric records while tolerating an unfinished tail."""
    result = {"step": None, "total_steps": total_steps, "valid_records": 0,
              "invalid_records": 0, "unfinished_tail": False,
              "last_write_at_utc": None, "seconds_since_write": None}
    try:
        text = path.read_text()
        stamp = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc)
    except FileNotFoundError:
        return result
    except OSError as error:
        result["read_error"] = str(error)
        return result
    result.update(last_write_at_utc=stamp.isoformat(),
                  seconds_since_write=max(0.0,(now-stamp).total_seconds()))
    lines = text.splitlines()
    steps, timings = [], []
    for i,line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            step = row.get("step", row.get("data",{}).get("training/global_step"))
            if isinstance(step,bool) or not isinstance(step,(int,float)) or not math.isfinite(step) or int(step)!=step or step<0:
                raise ValueError("Invalid metric step")
            result["valid_records"] += 1
            steps.append(int(step))
            duration = row.get("data",{}).get("perf/time_per_step")
            if isinstance(duration,(int,float)) and not isinstance(duration,bool) and math.isfinite(duration) and duration>0:
                timings.append(float(duration))
        except (ValueError, TypeError, AttributeError):
            if i == len(lines)-1 and not text.endswith("\n"):
                result["unfinished_tail"] = True
            else:
                result["invalid_records"] += 1
    result["step"] = max(steps) if steps else None
    result["last_step_seconds"] = timings[-1] if timings else None
    return result


def command_value(command, option):
    if option not in command:
        return None
    index = command.index(option)+1
    return command[index] if index < len(command) else None


def training_name(job):
    return command_value(job.get("command",[]),"--exp") or job["id"].removeprefix("reuse_")


def training_label(name):
    match = re.fullmatch(r"(?:ipc_check|formal)_(answer|conflict|tiered|sft|sft_answer)_s(\d+)", name)
    return f"{METHOD_ZH[match.group(1)]}，重复 {match.group(2)}" if match else name


def evaluation_progress(root, job):
    """Check summary completeness only, without reading weights or predictions."""
    command = job.get("command",[])
    kind = "challenge" if any(str(x).endswith("eval_challenge.py") for x in command) else command_value(command,"--split")
    if kind is None:
        kind = "unknown"
    expected = {"dev":644,"test":702,"challenge":720}.get(kind)
    summary_files = [p for p in job.get("outputs",[]) if str(p).endswith(".summary.json")]
    result = {"split":kind, "expected_inputs":expected, "summary_complete":False,
              "n_inputs":None, "summary_path":None, "summary_note":"结果摘要尚未生成"}
    if len(summary_files)!=1:
        result["summary_note"] = "任务没有唯一结果摘要路径"
        return result
    path = relative_path(root,summary_files[0])
    result["summary_path"] = str(path.relative_to(root))
    summary,error = read_json(path)
    if error:
        result["summary_note"] = error
        return result
    if not isinstance(summary,dict):
        result["summary_note"] = "结果摘要不是JSON对象"
        return result
    n_inputs = summary.get("n_inputs" if kind=="challenge" else "n")
    result["n_inputs"] = n_inputs
    complete = summary.get("status")=="complete" and expected is not None and n_inputs==expected
    if kind=="challenge":
        complete = complete and summary.get("partial") is False
    else:
        complete = complete and summary.get("complete_pair_coverage") is True
    prediction_path = path.with_name(path.name.removesuffix(".summary.json")+".jsonl")
    try:
        prediction_present = prediction_path.is_file() and prediction_path.stat().st_size>0
    except OSError:
        prediction_present = False
    result.update(summary_complete=bool(complete and prediction_present),
                  predictions_present=prediction_present,
                  summary_note="完整摘要和预测文件已生成" if complete and prediction_present else "摘要尚未完整或预测文件缺失",
                  evaluation_seconds=summary.get("seconds"),
                  completed_at_utc=summary.get("completed_at_utc"))
    return result


def tail_error(path):
    """Return a short error clue from the last 64 KiB; a clue is not job status."""
    try:
        with path.open("rb") as stream:
            stream.seek(max(0,path.stat().st_size-65536))
            tail = stream.read().decode("utf-8",errors="replace")
        stamp = dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat()
    except OSError:
        return None
    lines = [ANSI.sub("",s).strip() for s in tail.splitlines()]
    relevant = [s for s in lines if ERROR_LINE.search(s)]
    if not relevant:
        return None
    return {"clue":relevant[-1][-600:],"log_last_write_at_utc":stamp}


def elapsed_seconds(entry, now):
    start = parse_time(entry.get("started_at"))
    if not start:
        return None
    finish = parse_time(entry.get("finished_at")) if entry.get("status") in ("succeeded","failed","blocked") else None
    return max(0.0,((finish or now)-start).total_seconds())


def build_report(root, now=None, stale_seconds=120):
    """Build a snapshot from this project's manifest, state, metrics and summaries."""
    root = root.resolve()
    now = now or dt.datetime.now(dt.timezone.utc)
    manifest,error = read_json(root/"experiments/final_manifest.json")
    if error or not isinstance(manifest,dict) or not isinstance(manifest.get("jobs"),list):
        raise ValueError(f"无法读取最终任务清单：{error or 'jobs格式不正确'}")
    state,state_error = read_json(root/"outputs/final_queue/state.json")
    state = state if isinstance(state,dict) else {}
    entries = state.get("jobs",{})
    if not isinstance(entries,dict):
        raise ValueError("最终队列state中的jobs不是对象")
    jobs,errors,warnings = [],[],[]
    for definition in manifest["jobs"]:
        name = definition["id"]
        entry = entries.get(name,{})
        status = entry.get("status","pending")
        category = "reused_training" if definition.get("reused") else (
                   "new_training" if definition.get("kind")=="train" else "evaluation")
        record = {"id":name,"category":category,"status":status,
                  "status_zh":STATUS_ZH.get(status,status),"started_at":entry.get("started_at"),
                  "finished_at":entry.get("finished_at"),
                  "elapsed_seconds":elapsed_seconds(entry,now),"attempts":entry.get("attempts",0),
                  "gpus":entry.get("gpus",[]),"waiting_for":entry.get("waiting_for")}
        if category in ("new_training","reused_training"):
            run = training_name(definition)
            record.update(run=run,label=training_label(run))
            if category=="new_training":
                path=root/"outputs"/run/"metrics.jsonl"
                record["metrics"]=metric_progress(path,now)
                record["metrics_path"]=str(path.relative_to(root))
                if record["metrics"]["invalid_records"]:
                    warnings.append(f"{name}：有{record['metrics']['invalid_records']}条无法解析的完整metrics记录")
        else:
            record.update(evaluation_progress(root,definition))
        dependencies = [d for d in definition.get("depends",[]) if entries.get(d,{}).get("status") not in ("succeeded","reused")]
        missing = [str(p) for p in definition.get("requires",[]) if not relative_path(root,p).exists()]
        record["unfinished_dependencies"] = dependencies
        record["missing_required_files"] = missing
        log_path = root/"outputs/final_queue"/(name+".log")
        record["log_path"] = str(log_path.relative_to(root))
        clue = tail_error(log_path)
        for previous in entry.get("history",[]):
            if previous.get("reason"):
                errors.append({"job":name,"at_utc":previous.get("finished_at"),
                    "reason":str(previous["reason"]),"current_status":status,
                    "resolved":status in ("succeeded","reused"),"source":"state_history",
                    "log_path":record["log_path"]})
        if status in ("failed","blocked"):
            errors.append({"job":name,"at_utc":entry.get("finished_at",state.get("updated_at")),
                "reason":str(entry.get("reason","任务未完成")),"current_status":status,
                "resolved":False,"source":"state","log_path":record["log_path"],
                "log_clue":clue["clue"] if clue else None})
        elif clue:
            errors.append({"job":name,"at_utc":clue["log_last_write_at_utc"],
                "reason":clue["clue"],"current_status":status,"resolved":status in ("succeeded","reused"),
                "source":"log_tail","time_note":"该时间为日志最后写入时间，不一定是错误发生时间",
                "log_path":record["log_path"]})
        jobs.append(record)
    counts={}
    for category in ("new_training","reused_training","evaluation"):
        group=[j for j in jobs if j["category"]==category]
        counts[category]={"planned":len(group),"status_counts":dict(Counter(j["status"] for j in group)),
                         "completed":sum(j["summary_complete"] if category=="evaluation" else
                                         j["status"] in ("succeeded","reused") for j in group)}
    eval_splits={}
    for split in ("dev","test","challenge"):
        rr=[j for j in jobs if j["category"]=="evaluation" and j["split"]==split]
        eval_splits[split]={"planned":len(rr),"completed":sum(j["summary_complete"] for j in rr)}
    all_terminal = bool(jobs) and all(j["status"] in ("succeeded","reused","failed","blocked") for j in jobs)
    heartbeat_age=seconds_since(now,state.get("updated_at"))
    heartbeat_status = ("queue_finished" if all_terminal else
                        "unknown" if heartbeat_age is None else
                        "recent" if heartbeat_age<=stale_seconds else "stale")
    latest_finish=max((parse_time(j["finished_at"]) for j in jobs if parse_time(j["finished_at"])),default=None)
    started=parse_time(state.get("started_at"))
    queue_elapsed=max(0.0,((latest_finish if all_terminal and latest_finish else now)-started).total_seconds()) if started else None
    unique_errors={ (e["job"],e["at_utc"],e["reason"]):e for e in errors }
    errors=sorted(unique_errors.values(),key=lambda e:parse_time(e["at_utc"]) or dt.datetime.min.replace(tzinfo=dt.timezone.utc),reverse=True)
    try:
        pid=int((root/"outputs/final_queue/controller.pid").read_text().strip())
    except (OSError,ValueError):
        pid=None
    if state_error:
        warnings.append("队列状态："+state_error)
    return {"generated_at_utc":now.isoformat(),"root":str(root),"counts":counts,"evaluation_splits":eval_splits,
            "queue_started_at":state.get("started_at"),"queue_elapsed_seconds":queue_elapsed,
            "controller":{"pid_from_file":pid,"pid_is_not_a_liveness_check":True,
                "last_heartbeat_at_utc":state.get("updated_at"),"heartbeat_age_seconds":heartbeat_age,
                "heartbeat_status":heartbeat_status,"stale_threshold_seconds":stale_seconds},
            "jobs":jobs,"latest_errors":errors[:10],"warnings":warnings,
            "notes":["本报告只读任务清单、状态、日志、训练metrics和结果摘要，不加载模型权重。",
                     "评测完成数检查摘要状态、样本数和预测文件存在性，不替代最终逐条重评分审计。",
                     "step=200不代表导出和评测已完成；训练完成以队列确认状态为准。",
                     "重复刷新本脚本即可更新；报告不是后台监控进程。"]}


def duration(seconds):
    if seconds is None:
        return "—"
    seconds=int(seconds)
    if seconds<60:
        return f"{seconds}秒"
    if seconds<3600:
        return f"{seconds//60}分{seconds%60:02d}秒"
    return f"{seconds//3600}小时{seconds%3600//60:02d}分"


def md_escape(value):
    return str(value).replace("|",r"\|").replace("\n"," ")


def readable_error(reason):
    """Keep the report short; preserve the original diagnostic in progress.json."""
    if "IncompleteSnapshotError" in reason:
        return "此前本地模型缓存文件检查失败"
    if "outputs_valid=False" in reason:
        return "此前进程退出，结果未通过完整性检查"
    if reason=="A required experiment failed":
        return "所需前置实验失败"
    match=re.search(r"([\w.]*(?:Error|Exception)):",reason)
    if match:
        return match.group(1).split(".")[-1]+"（详细原因见日志）"
    return md_escape(reason[:180])


def markdown(report):
    """Keep interpretation visible: waiting, partial outputs and recovered errors differ."""
    counts=report["counts"]; controller=report["controller"]
    lines=["# 最终实验进度", "",
           f"更新时间：{report['generated_at_utc']}（UTC）。队列已用时：{duration(report['queue_elapsed_seconds'])}。","",
           f"- 新训练：**{counts['new_training']['completed']}/{counts['new_training']['planned']}** 完成。",
           f"- 复用训练：**{counts['reused_training']['completed']}/{counts['reused_training']['planned']}** 已确认。",
           f"- 最终评测：**{counts['evaluation']['completed']}/{counts['evaluation']['planned']}** 已生成完整摘要。",""]
    descriptions={"recent":"最近仍在更新","stale":"超过阈值未更新，请查看控制器日志",
                  "queue_finished":"队列已结束，心跳停止更新属正常现象","unknown":"尚无可用心跳"}
    lines += [f"控制器：{descriptions[controller['heartbeat_status']]}；最近更新距现在 {duration(controller['heartbeat_age_seconds'])}。",
              "心跳来自state.json写入时间，不能单独证明每条训练都在前进。","",
              "## 新训练", "",
              "| 实验 | 状态 | 已记录步数 | 本次尝试用时 | 最近metrics写入距现在 |",
              "|---|---|---:|---:|---:|"]
    for job in report["jobs"]:
        if job["category"]!="new_training":
            continue
        metrics=job["metrics"];step=metrics["step"]
        step_text=f"{step}/200" if step is not None else "尚未记录/200"
        state=job["status_zh"]
        if job["status"]=="pending" and job["unfinished_dependencies"]:
            state+="（等前置训练）"
        if step==200 and job["status"]=="running":
            state+="（等保存/确认）"
        lines.append(f"| {md_escape(job['label'])} | {state} | {step_text} | {duration(job['elapsed_seconds'])} | {duration(metrics['seconds_since_write'])} |")
    lines += ["","200步后还需保存模型、验证并由队列确认完成。没有metrics记录不代表已经完成0步训练。","",
              "## 评测", "", "| 数据 | 已完成 | 输入数/模型 |","|---|---:|---:|"]
    for split,label,n in (("dev","开发集",644),("test","最终Test",702),("challenge","故事变化挑战集",720)):
        row=report["evaluation_splits"][split]
        lines.append(f"| {label} | {row['completed']}/{row['planned']} | {n} |")
    if report["evaluation_splits"]["test"]["completed"]==0:
        lines += ["","最终Test尚无完成的评测结果；相关任务可能正在等待训练完成。"]
    running=[j for j in report["jobs"] if j["status"]=="running" and j["category"]=="evaluation"]
    if running:
        lines += ["","正在评测："+", ".join(f"{j['id']}（{duration(j['elapsed_seconds'])}）" for j in running)+"。"]
    lines += ["","## 最近错误与重试",""]
    if not report["latest_errors"]:
        lines.append("状态和近期日志中没有发现错误记录。")
    shown=set()
    for error in report["latest_errors"]:
        if error["job"] in shown or len(shown)>=5:
            continue
        shown.add(error["job"])
        qualifier="已恢复完成" if error["resolved"] else "当前"+STATUS_ZH.get(error["current_status"],error["current_status"])
        clue="日志线索，不等同于任务失败" if error["source"]=="log_tail" else "失败/重试记录"
        lines.append(f"- {error['job']}：{qualifier}；{clue}。{readable_error(error['reason'])}。日志：{error['log_path']}。")
        if error.get("log_clue"):
            lines.append("  "+readable_error(error["log_clue"]))
    if report["warnings"]:
        lines += ["","## 读取提示",""]+["- "+md_escape(s) for s in report["warnings"]]
    lines += ["","详细记录见同目录progress.json；运行日志在outputs/final_queue/。",
              "本报告不读取模型权重、不启动或重启训练。评测数字以最终分析脚本的逐条审计为准。",""]
    return "\n".join(lines)


def atomic_text(path,text):
    """Replace only the requested report file after a complete temporary write."""
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                     prefix=path.name+".",suffix=".tmp",delete=False) as stream:
        stream.write(text);temporary=Path(stream.name)
    try:
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEFAULT_ROOT,help="Project checkout root")
    parser.add_argument("--output-dir",type=Path,default=None,help="Default: ROOT/results/final; relative paths are under ROOT")
    parser.add_argument("--stale-seconds",type=int,default=120,help="Heartbeat age that warrants checking the controller")
    args=parser.parse_args()
    if args.stale_seconds<=0:
        parser.error("--stale-seconds must be positive")
    root=args.root.resolve()
    out=args.output_dir or Path("results/final")
    out=out if out.is_absolute() else root/out
    report=build_report(root,stale_seconds=args.stale_seconds)
    out.mkdir(parents=True,exist_ok=True)
    atomic_text(out/"progress.json",json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    atomic_text(out/"progress.md",markdown(report))
    c=report["counts"]
    print(f"新训练 {c['new_training']['completed']}/{c['new_training']['planned']}；"
          f"复用 {c['reused_training']['completed']}/{c['reused_training']['planned']}；"
          f"评测 {c['evaluation']['completed']}/{c['evaluation']['planned']}。报告：{out/'progress.md'}")


if __name__=="__main__":
    main()
