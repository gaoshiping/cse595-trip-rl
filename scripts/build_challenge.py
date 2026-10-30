"""Build a frozen, model-independent TRIP challenge set from dev and authored contrasts.

Only the development split is selected. Human review is explicitly pending.
Lexical/syntactic paraphrases preserve entities, sentence order, and gold states.
The synthetic context contrasts are separate from the dev perturbation benchmark.
"""
import argparse
import copy
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import trip_data
from trip_data import ADJ, ROOT

OUT = Path(ROOT) / "data/challenge"


def load_dev(source=None):
    """Read only the dev split, optionally from a separately downloaded file."""
    previous = trip_data.ORIG
    if source is not None:
        trip_data.ORIG = str(Path(source).expanduser().resolve())
    try:
        if not Path(trip_data.ORIG).is_file():
            raise FileNotFoundError(
                "Original TRIP data is missing. Download data/orig/www_2s_new.json "
                "or pass --source /path/to/www_2s_new.json."
            )
        return trip_data.load("dev")
    finally:
        # The override is confined to this call; other code keeps its own source.
        trip_data.ORIG = previous

# One substitution per sentence avoids cascades such as began -> started -> began.
# These are local verbal rewrites, not entity renaming. Every applied edit is saved.
RULES = [
    ("try_switch_on", r"\btried to turned on\b", "tried to switch on"),
    ("switch_on", r"\bturned on\b", "switched on"),
    ("switch_off", r"\bturned off\b", "switched off"),
    ("start_activity", r"\bbegan\b", "started"),
    ("begin_activity", r"\bstarted\b(?= (?:to\b|[A-Za-z]+ing\b))", "began"),
    ("unable", r"\bcould not\b", "was unable to"),
    ("cannot_contraction", r"\bcouldn't\b", "could not"),
    ("search", r"\blooked for\b", "searched for"),
    ("discard", r"\bthrew away\b", "discarded"),
    ("remove", r"\btook out\b", "removed"),
    ("close_up", r"\bclosed up\b", "shut"),
    ("shut", r"\bclosed\b", "shut"),
    ("open", r"\bopened up\b", "opened"),
    ("approach", r"\bwalked over to\b", "walked to"),
    ("enter", r"\bwalked into\b", "entered"),
    ("wish", r"\bwanted to\b", "wished to"),
    ("realize", r"\bfound out that\b", "realized that"),
    ("no_power", r"\bhad no power\b", "was without power"),
    ("cut_pieces", r"\bcut up ([^.,;]+?)(?= with\b| to\b| and\b|\.|$)", r"cut \1 into pieces"),
    ("park_car", r"\bput her car in the garage\b", "parked her car in the garage"),
    ("place", r"\bput (?=(?:the|his|her|a|some)\b)(?=[^.]*\b(?:in|into|under|onto)\b)", "placed "),
]

# A side event explicitly elsewhere cannot repair or cause the focal contradiction.
DISTRACTORS = [
    "Elsewhere, a librarian sorted a stack of books.",
    "In a different building, a painter cleaned a paintbrush.",
    "Across town, a gardener watered a flower bed.",
    "Elsewhere, a baker placed a tray on a shelf.",
    "In another building, a visitor folded a paper map.",
    "Across town, a clerk sharpened a pencil.",
    "Elsewhere, a musician placed a violin in its case.",
    "In a different building, a worker wiped a window.",
    "Across town, a shopkeeper counted some coins.",
    "Elsewhere, a reader turned a page in a magazine.",
]


def rewrite_sentence(sentence):
    # In TRIP, "put a whole bottle of bleach into the bathtub" can mean
    # emptying its contents. "Placed" would favor moving the container itself.
    # Preserve this ambiguity rather than silently changing the gold meaning.
    if sentence == "John put the whole bottle of bleach into the bathtub in order to clean it.":
        return sentence, None
    for name, pattern, replacement in RULES:
        # "put his shirt on" describes dressing, not placement. Leave it untouched.
        if name == "place" and re.search(r"\bput\b.*\b(?:on|out|off|away|together)\b", sentence):
            continue
        new, n = re.subn(pattern, replacement, sentence, count=1)
        if n and new != sentence:
            return new, name
    return sentence, None


def paraphrase(ex):
    """Apply local rewrites while keeping entities and gold states unchanged."""
    result = copy.deepcopy(ex)
    edits = []
    cache = {}
    for story_index, story in enumerate(result["stories"]):
        for i, sentence in enumerate(story):
            if sentence not in cache:
                cache[sentence] = rewrite_sentence(sentence)
            new, rule = cache[sentence]
            story[i] = new
            if rule:
                edits.append({"story": story_index, "sentence_index": i,
                              "before": sentence, "after": new, "rule": rule})
    return result, edits


def decorate(ex, source, kind):
    ex["source_id"] = source["example_id"]
    ex["source_split"] = "dev"
    ex["source_base_id"] = source["example_id"].split("-")[0]
    ex["group_id"] = "dev:" + ex["source_base_id"]
    ex["variant"] = kind
    ex["example_id"] = source["example_id"] + "__" + kind
    ex["review"] = {"construction": "rule_based_dev_perturbation",
                    "rules_reviewed_by": "AI assistant",
                    "human_review_status": "pending"}
    return ex


def insert_distractor(source, sentence, index):
    """Insert the same side event in both stories and shift every gold index."""
    ex = copy.deepcopy(source)
    for story in ex["stories"]:
        story.insert(index, sentence)
    remap = lambda k: k + (k >= index)
    ex["confl_pairs"] = [[remap(i), remap(j)] for i, j in source["confl_pairs"]]
    ex["gold_states"] = {f"{remap(i)}-{remap(j)}": copy.deepcopy(source["gold_states"][f"{i}-{j}"])
                         for i, j in source["confl_pairs"]}
    if isinstance(ex.get("breakpoint"), int):
        ex["breakpoint"] = remap(ex["breakpoint"])
    ex["transformation"] = {"inserted_index": index, "inserted_sentence": sentence,
                            "index_mapping": {str(i): remap(i) for i in range(len(source["stories"][0]))}}
    return ex


def build_perturbations(dev, count, seed):
    """Select eligible dev pairs without model outputs, then create all variants."""
    candidates = []
    for ex in dev:
        rewritten, edits = paraphrase(ex)
        # Require at least two different original sentences to be rewritten.
        if len({e["before"] for e in edits}) >= 2:
            candidates.append((ex, rewritten, edits))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected, used_bases = [], set()
    for item in candidates:
        base = item[0]["example_id"].split("-")[0]
        if base not in used_bases:
            selected.append(item)
            used_bases.add(base)
        if len(selected) == count:
            break
    # Some TRIP pairs share an underlying story; keep them linked in group_id.
    selected_ids = {x[0]["example_id"] for x in selected}
    for item in candidates:
        if len(selected) == count:
            break
        if item[0]["example_id"] not in selected_ids:
            selected.append(item)
            selected_ids.add(item[0]["example_id"])
    if len(selected) != count:
        raise ValueError(f"Need {count} dev pairs; only {len(selected)} meet rewrite criteria")
    selected.sort(key=lambda item: item[0]["example_id"])
    rows = []
    for k, (original, rewritten, edits) in enumerate(selected):
        src = decorate(copy.deepcopy(original), original, "original")
        src["transformation"] = {"description": "Unmodified official development pair"}
        para = decorate(rewritten, original, "paraphrase")
        para["transformation"] = {"edits": edits,
                                  "description": "Conservative verbal rewrites; not unrestricted paraphrases"}
        # Insert between events, rotating positions, rather than always appending.
        at = 1 + k % (len(original["stories"][0]) - 1)
        dist = decorate(insert_distractor(original, DISTRACTORS[k % len(DISTRACTORS)], at), original, "distractor")
        rows.extend([src, para, dist])
    return rows


def build_contrasts(templates):
    """Keep differing events fixed; change the shared continuation to flip labels."""
    rows = []
    for k, t in enumerate(templates):
        group = f"context_{k + 1:02d}"
        for required in (0, 1):
            stories = [[t["setup"], event, t["bridge"], t["continuations"][required], t["closing"]]
                       for event in t["events"]]
            state = {"entity": t["entity"], "attribute": t["attribute"],
                     "after_i": ADJ[t["attribute"]][1 - required],
                     "needed_by_j": ADJ[t["attribute"]][required]}
            golds = [state]
            for alias in t.get("entity_aliases", []):
                golds.append(dict(state, entity=alias))
            for alt in t.get("alternate_attributes", []):
                golds.append({"entity": t["entity"], "attribute": alt,
                              "after_i": ADJ[alt][1 - required], "needed_by_j": ADJ[alt][required]})
            rows.append({"example_id": f"{group}_v{required}", "label": required,
                         "stories": stories, "breakpoint": 3, "confl_pairs": [[1, 3]],
                         "gold_states": {"1-3": {"contra": golds, "nondefault": golds}},
                         "source_id": None, "source_split": "authored_synthetic",
                         "source_base_id": None, "group_id": group, "variant": "context_contrast",
                         "context_version": required,
                         "provenance": {"description": "AI-authored synthetic physical-state contrast, not an original TRIP item",
                                        "inspiration_dev_ids": t["inspiration_dev_ids"],
                                        "ontology": "TRIP physical properties and binary state values"},
                         "review": {"construction": "AI_authored_scenario",
                                    "rules_reviewed_by": "AI assistant",
                                    "human_review_status": "pending"},
                         "rationale": t["rationales"][required]})
    return rows


def write_review_packet(rows, out):
    """Create a worksheet once; never erase classmates' existing judgments."""
    if (out / "human_review.tsv").exists():
        print(f"Keeping existing review worksheet: {out / 'human_review.tsv'}")
        return
    with (out / "human_review.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=[
            "example_id", "variant", "source_id", "story_a", "story_b", "proposed_plausible",
            "proposed_conflicts", "proposed_states", "exactly_one_plausible", "meaning_preserved",
            "gold_correct", "reviewer", "decision", "notes"])
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(example_id=r["example_id"], variant=r["variant"], source_id=r["source_id"],
                                 story_a=" | ".join(f"{i+1}. {s}" for i,s in enumerate(r["stories"][0])),
                                 story_b=" | ".join(f"{i+1}. {s}" for i,s in enumerate(r["stories"][1])),
                                 proposed_plausible="AB"[r["label"]],
                                 proposed_conflicts=json.dumps([[i+1,j+1] for i,j in r["confl_pairs"]]),
                                 proposed_states=json.dumps(r["gold_states"], ensure_ascii=False), decision="pending"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=595)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--source", type=Path, help="Optional original www_2s_new.json outside this repository")
    p.add_argument("--overwrite", action="store_true", help="Explicitly allow a new corpus version")
    args = p.parse_args()
    templates_path = OUT / "contrast_templates.json"
    templates = json.loads(templates_path.read_text())
    dev = load_dev(args.source)
    rows = build_perturbations(dev, args.count, args.seed) + build_contrasts(templates)
    dev_ids = {d["example_id"] for d in dev}
    assert all(set(r.get("provenance", {}).get("inspiration_dev_ids", [])) <= dev_ids for r in rows)
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "challenge_v1.jsonl"
    if target.exists() and target.read_text() != payload:
        if not args.overwrite:
            raise SystemExit("Refusing to change frozen challenge_v1.jsonl; use a new output directory/version")
        if (args.out / "human_review.tsv").exists():
            raise SystemExit("Existing review worksheet belongs to the previous corpus; use a new --out directory")
    target.write_text(payload)
    sha = hashlib.sha256(payload.encode()).hexdigest()
    manifest = {"version": "v1", "seed": args.seed, "sha256": sha,
                "n_pairs": len(rows), "n_prompts_both_orders": len(rows)*2,
                "counts": dict(Counter(r["variant"] for r in rows)),
                "source_dev_pair_ids": [r["source_id"] for r in rows if r["variant"] == "original"],
                "source_dev_base_count": len({r["source_base_id"] for r in rows if r["source_base_id"]}),
                "context_group_count": len({r["group_id"] for r in rows if r["variant"] == "context_contrast"}),
                "templates_sha256": hashlib.sha256(templates_path.read_bytes()).hexdigest(),
                "test_examples_selected": 0, "human_review_status": "pending",
                "selection_uses_model_predictions": False,
                "notes": ["Paraphrases use conservative verbal rewrites, not free-form reauthoring.",
                          "Distractors are unrelated events explicitly elsewhere.",
                          "Context contrasts are synthetic and reported separately from dev-derived perturbations.",
                          "Gold labels are inherited/remapped or AI-authored; human validation is pending."]}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    write_review_packet(rows, args.out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
