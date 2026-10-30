"""Integrity checks for challenge provenance, transformations, labels and metrics.

These checks verify annotation consistency, not independent human judgments.
"""
import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_challenge import load_dev, paraphrase, insert_distractor
from eval_challenge import read_data, summarize
from trip_common import build_items, score, well_formed


def validate(path, source=None):
    """Check provenance, remapped labels and scoring without loading a model."""
    data=read_data(path)
    dev={r["example_id"]:r for r in load_dev(source)}
    manifest=json.loads(path.with_name("manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["sha256"]
    by_id={r["example_id"]:r for r in data}
    contexts=defaultdict(list)
    synthetic_scores=[]
    for ex in data:
        assert ex["label"] in (0,1)
        assert len(ex["stories"])==2 and len(ex["stories"][0])==len(ex["stories"][1])
        assert sum(a!=b for a,b in zip(*ex["stories"]))==1
        assert ex["review"]["human_review_status"]=="pending"
        for i,j in ex["confl_pairs"]:
            assert 0<=i<j<len(ex["stories"][0])
            gold=ex["gold_states"][f"{i}-{j}"]
            assert gold["contra"] or gold["nondefault"]
        if ex["variant"]=="context_contrast":
            assert ex["source_id"] is None and ex["source_split"]=="authored_synthetic"
            assert all(k in dev for k in ex["provenance"]["inspiration_dev_ids"])
            contexts[ex["group_id"]].append(ex)
        else:
            assert ex["source_id"] in dev and ex["source_split"]=="dev"
            src=dev[ex["source_id"]]
            if ex["variant"]=="original":
                assert ex["stories"]==src["stories"]
                assert ex["gold_states"]==src["gold_states"]
            elif ex["variant"]=="paraphrase":
                expected,edits=paraphrase(src)
                assert ex["stories"]==expected["stories"]
                assert ex["gold_states"]==src["gold_states"]
                assert ex["transformation"]["edits"]==edits
                assert len({x["before"] for x in edits})>=2
                assert ex["stories"]!=src["stories"]
            elif ex["variant"]=="distractor":
                tr=ex["transformation"]
                expected=insert_distractor(src,tr["inserted_sentence"],tr["inserted_index"])
                for key in ("stories","confl_pairs","gold_states"):
                    assert ex[key]==expected[key]
                for new,old in zip(ex["stories"],src["stories"]):
                    stripped=list(new);stripped.pop(tr["inserted_index"]);assert stripped==old
            else:
                raise AssertionError(ex["variant"])
    for group,versions in contexts.items():
        assert len(versions)==2
        a,b=sorted(versions,key=lambda r:r["context_version"])
        assert a["label"]!=b["label"]
        for story_a,story_b in zip(a["stories"],b["stories"]):
            assert [i for i,(x,y) in enumerate(zip(story_a,story_b)) if x!=y]==[3]
        assert a["stories"][0][3]==a["stories"][1][3]
        assert b["stories"][0][3]==b["stories"][1][3]
    for item in build_items(data,"full"):
        ex=by_id[item["example_id"]]
        i,j=ex["confl_pairs"][0]
        gs=ex["gold_states"][f"{i}-{j}"]
        state=copy.deepcopy((gs["contra"] or gs["nondefault"])[0])
        # Null annotation values are retained rather than inventing missing facts.
        pred={"plausible":item["gold_letter"],"conflict":[i+1,j+1],"state":state}
        result=score(item,ex,pred)
        assert result["accuracy"]==result["consistency"]==result["verif_strict"]==1,(item["example_id"],state,result)
        assert well_formed(pred)
        bad=copy.deepcopy(pred);bad["plausible"]="B" if pred["plausible"]=="A" else "A"
        assert score(item,ex,bad)["verif_strict"]==0
        bad=copy.deepcopy(pred);bad["conflict"]=[0,0]
        assert score(item,ex,bad)["consistency"]==0
        result.update(example_id=ex["example_id"],swap=item["swap"],format_ok=True,truncated=False,
                      **{k:ex.get(k) for k in ("source_id","source_base_id","group_id","variant","context_version")})
        synthetic_scores.append(result)
    report=summarize(synthetic_scores)
    assert all(v["verif_strict"]==1 for v in report["by_variant"].values())
    assert report["context_contrasts"]["accuracy_both_versions_both_orders"]==1
    assert report["paired_perturbations"]["paraphrase"]["accuracy"]["change"]==0
    # A constant display-letter guess can never solve both context versions.
    constant=[]
    for item in build_items(data,"full"):
        ex=by_id[item["example_id"]]
        row={"accuracy":int(item["gold_letter"]=="A"),"consistency":0,"verif_strict":0,
             "format_ok":False,"parsed":True,"truncated":False,"example_id":ex["example_id"],
             "swap":item["swap"], **{k:ex.get(k) for k in ("source_id","group_id","variant","context_version")}}
        constant.append(row)
    constant_report=summarize(constant)
    assert constant_report["context_contrasts"]["accuracy_both_versions"]==0
    assert all(v["accuracy"]==.5 for v in constant_report["by_variant"].values())
    return {"checks":"passed","n_pairs":len(data),"n_prompts":len(synthetic_scores),
            "counts":dict(Counter(r["variant"] for r in data)),"n_context_groups":len(contexts),
            "sha256":manifest["sha256"],"gold_response_A_C_V":1.0,
            "constant_A_accuracy":.5,"constant_A_context_both_versions":0,
            "human_review_status":"pending",
            "note":"Oracle and constant-A rows are integrity tests, not model experiment results."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/challenge/challenge_v1.jsonl"))
    p.add_argument("--out",type=Path,default=Path("results/formal/challenge_setup/validation.json"))
    p.add_argument("--source",type=Path,help="Optional original www_2s_new.json outside this repository")
    args=p.parse_args()
    result=validate(args.data,args.source)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
