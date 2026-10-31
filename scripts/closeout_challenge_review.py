"""Publish an item-level AI semantic review without changing challenge labels.

The source-specific judgments were written after reading all 100 original
pairs, 148 distinct rewrites and both versions of all 30 synthetic contexts.
This script adds exact transformation evidence and reruns structural checks;
it does not substitute a programmatic check for a human annotation.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path

from validate_challenge import validate

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_review(data_path, notes_path):
    data = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    notes = {}
    for line in notes_path.read_text().splitlines():
        source, flags, note = line.split("|", 2)
        assert source not in notes
        notes[source] = (flags.split(",") if flags else [], note)
    assert set(notes) == {r["source_id"] for r in data if r["variant"] == "original"}
    rows = []
    for ex in data:
        source = ex.get("source_id")
        flags, source_note = notes[source] if source else ([], "新编情境已逐组阅读两个版本；明确的无进一步状态变化条件排除了隐含修复。")
        variant = ex["variant"]
        if variant == "original":
            variant_note = "已核对完整A/B故事与标注；此行直接沿用开发集原文。"
            meaning = "not_applicable"
        elif variant == "paraphrase":
            unique = sorted({(e["before"], e["after"]) for e in ex["transformation"]["edits"]})
            variant_note = "结合原故事审读后未发现新增的标签改变；局部改写：" + "；".join(a + " → " + b for a, b in unique)
            if source in ("222-C0", "222-C1"):
                variant_note += "；整瓶漂白剂原句保持不变，原句歧义仍保留。"
            meaning = "AI_supported_local_rewrite"
        elif variant == "distractor":
            transform = ex["transformation"]
            variant_note = (f'第{transform["inserted_index"] + 1}句插入“{transform["inserted_sentence"]}”；'
                            "事件明确发生在别处，未作用于主故事物体；两段同样插入，冲突与状态索引已按插入位置平移。")
            meaning = "AI_supported_unrelated_insertion"
        else:
            i, j = ex["confl_pairs"][0]
            bad = ex["stories"][1 - ex["label"]]
            state = ex["gold_states"][f"{i}-{j}"]["contra"][0]
            variant_note = (f'不合理段第{i+1}句“{bad[i]}”确立{state["entity"]}的{state["attribute"]}='
                            f'{state["after_i"]}；第{j+1}句“{bad[j]}”要求{state["needed_by_j"]}。'
                            "第3句明确无进一步改变；另一段建立了结尾需要的状态。两个版本结尾改变后，合理段从A翻转到B。")
            meaning = "not_a_paraphrase_context_changes_label"
        partial = sum(not g["contra"] for g in ex["gold_states"].values())
        rows.append({
            "example_id": ex["example_id"], "variant": variant, "source_id": source or "",
            "source_base_id": ex.get("source_base_id") or "", "group_id": ex["group_id"],
            "gold_plausible": "AB"[ex["label"]],
            "gold_conflicts_1based": json.dumps([[i+1,j+1] for i,j in ex["confl_pairs"]]),
            "reviewer_type": "AI_assistant", "human_review_status": "pending",
            "decision": "ambiguous_or_annotation_review" if flags else "supported_under_stated_conventions",
            "flagged": int(bool(flags)), "flags": ";".join(flags),
            "label_ambiguity": int("label_ambiguity" in flags),
            "meaning_preserved_review": meaning,
            "source_semantic_review_zh": source_note, "variant_semantic_review_zh": variant_note,
            "state_annotation_note_zh": (f"{partial}个金标准冲突对只有非默认/部分状态候选；V沿用现有评分口径，不能理解为每个状态字段均有完整因果标注。"
                                         if partial else "金标准含双端状态候选；语义与实体疑点见本行具体审阅意见。"),
            "story_a": json.dumps(ex["stories"][0], ensure_ascii=False),
            "story_b": json.dumps(ex["stories"][1], ensure_ascii=False),
        })
    assert len(rows) == 360 and len({r["example_id"] for r in rows}) == 360
    return rows, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/challenge/challenge_v1.jsonl")
    parser.add_argument("--out_dir", type=Path, default=ROOT/"results/formal/closeout_d")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    notes_path = args.out_dir/"source_review_notes.txt"
    human = args.data.with_name("human_review.tsv")
    before = {str(p.relative_to(ROOT)): sha(p) for p in (args.data, human)}
    rows, notes = build_review(args.data, notes_path)
    validation = validate(args.data)
    with (args.out_dir/"assistant_review.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    flagged = [r["example_id"] for r in rows if r["flagged"]]
    label_flags = [r["example_id"] for r in rows if r["label_ambiguity"]]
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "review_type": "item_level_AI_semantic_review", "human_review_completed": False,
        "corpus_sha256": sha(args.data), "source_notes_sha256": sha(notes_path),
        "assistant_review_sha256": sha(args.out_dir/"assistant_review.tsv"),
        "coverage": dict(Counter(r["variant"] for r in rows)), "n_pairs": len(rows),
        "source_pairs_reviewed": len(notes), "source_pairs_flagged": sum(bool(v[0]) for v in notes.values()),
        "source_label_ambiguities": sum("label_ambiguity" in v[0] for v in notes.values()),
        "flags_by_category_sources": dict(Counter(flag for flags,note in notes.values() for flag in flags)),
        "flagged_pairs": len(flagged), "flagged_pair_ids": flagged,
        "label_ambiguity_pair_ids": label_flags,
        "sensitivity_masks": {"all": [], "exclude_label_ambiguity": label_flags, "exclude_all_review_flags": flagged},
        "source_review_references": [
            {"path": "results/formal/analysis_a/challenge_review.json", "sha256": sha(ROOT/"results/formal/analysis_a/challenge_review.json")},
            {"path": "results/formal/challenge_setup/semantic_review.json", "sha256": sha(ROOT/"results/formal/challenge_setup/semantic_review.json")},
        ],
        "review_scope": [
            "Read all 100 source pairs and their labels/conflicts; manually authored one concrete source note per pair.",
            "Read all 148 distinct before/after rewrites in source context; no new semantic failure identified.",
            "Inspected the unrelated insertion designs and checked every inserted sentence/index against full source stories.",
            "Read both continuations and opposing events for all 30 synthetic groups (60 pairs).",
            "Programmatic provenance/index/scoring checks were reused and rerun; these are distinct from semantic judgments.",
            "AI review is not a blind human audit. Earlier aggregate model results were known; flags were based on story/annotation content, not per-item model success.",
            "Ambiguous means review recommended, not that the official TRIP label is proven incorrect. Typical-world and state-persistence conventions remain relevant.",
            "Do not relabel or remove examples from primary results. Sensitivity masks are additional analyses, shared across all models.",
        ],
        "validation": validation, "preserved_original_hashes": before,
    }
    after = {str(p.relative_to(ROOT)): sha(p) for p in (args.data, human)}
    assert before == after, "Original data or human review sheet changed"
    (args.out_dir/"review_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    lines = ["D：逐条语义审阅（AI 辅助，非真人标注）", "",
             "已审读360对：100原题、100局部改写、100无关事件、60新编情境。",
             f'100对原题中{report["source_pairs_flagged"]}对建议复核：'
             f'{report["source_label_ambiguities"]}对合理性/指代歧义，其余为状态或冲突对标注疑点。',
             f'疑点同步传播至其改写和干扰版本，共{len(flagged)}对（{len(flagged)*2}个双顺序输入）。',
             "这些不是确认官方标签错误；TRIP的‘不合理’包括日常用途、通常事件顺序与隐含状态约定。",
             "未发现改写或无关事件引入的新语义改变；原句已有歧义会保留到变换版本。",
             "60对新编情境在明确无进一步状态变化的条件下均支持各自标签；所有冲突位置仍固定为[2,4]。",
             "全部原标签保留。主比较仍使用完整720输入；额外分别排除合理性歧义、排除全部审阅标记来检验结论。",
             "assistant_review.tsv为逐条AI意见；原human_review.tsv未修改，真人审核仍待小组完成。",
             "旧AI记录主要是变换与索引审查；本次另补了100条具体原题语义意见，并把每条实际变换写入审阅表。", "", "建议优先复核的来源："]
    lines.extend(f"{source} [{','.join(flags)}] {note}" for source,(flags,note) in notes.items() if flags)
    (args.out_dir/"review_report_zh.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({k:report[k] for k in ("n_pairs","source_pairs_flagged","source_label_ambiguities","flagged_pairs","corpus_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
