"""Shared TRIP prompts, JSON parsing and scoring.

The scores are cumulative: A = correct story, C = A plus the correct conflict
pair, V = C plus matching physical-state evidence. Each rate uses all inputs
as its denominator; V is not conditional on A or C.
"""
import json
import re

from trip_data import ADJ, ATTS, head

ATT_LINES = "\n".join(
    f"- {a}: {ADJ[a][0]} / {ADJ[a][1]}" if a in ADJ else f"- {a}: (free text, e.g. where the entity is)"
    for a in ATTS)

FULL_TEMPLATE = """Story A:
{story_a}

Story B:
{story_b}

One of the two stories is physically implausible: at some sentence j, something happens that conflicts with the physical state of the world established by an earlier sentence i.

Answer with a single JSON object and nothing else:
{{"plausible": "A" or "B",
 "conflict": [i, j],
 "state": {{"entity": "...", "attribute": "...", "after_i": "...", "needed_by_j": "..."}}}}

- "plausible": the story that is physically plausible.
- "conflict": sentence numbers in the IMPLAUSIBLE story; i < j, and j is the sentence where the story breaks.
- "state": the entity whose physical state causes the conflict, the attribute, the state of the entity after sentence i ("after_i"), and the state that sentence j requires ("needed_by_j").
- "attribute" must be one of the following, and "after_i" / "needed_by_j" must be one of the two listed values:
{att_lines}"""

# Reasoning-first variant: the explanation (state, then location) is generated before the answer.
RF_TEMPLATE = """Story A:
{story_a}

Story B:
{story_b}

One of the two stories is physically implausible: at some sentence j, something happens that conflicts with the physical state of the world established by an earlier sentence i.

First explain the conflict, then give your answer. Answer with a single JSON object and nothing else, with the fields in this order:
{{"state": {{"entity": "...", "attribute": "...", "after_i": "...", "needed_by_j": "..."}},
 "conflict": {{"story": "A" or "B", "i": i, "j": j}},
 "plausible": "A" or "B"}}

- "state": the entity whose physical state causes the conflict, the attribute, the state of the entity after sentence i ("after_i"), and the state that sentence j requires ("needed_by_j").
- "conflict": the IMPLAUSIBLE story and the sentence numbers in it; i < j, and j is the sentence where the story breaks.
- "plausible": the story that is physically plausible.
- "attribute" must be one of the following, and "after_i" / "needed_by_j" must be one of the two listed values:
{att_lines}"""

DIFF_TEMPLATE = """Sentence A: {sent_a}
Sentence B: {sent_b}

Exactly one of these two sentences belongs to a physically plausible everyday story set in a home; the other one makes the story physically implausible. Which sentence is more likely to appear in a physically plausible story?

Answer with a single JSON object and nothing else:
{{"plausible": "A" or "B"}}"""


def number(sents):
    return "\n".join(f"{k + 1}. {s}" for k, s in enumerate(sents))


def build_items(data, mode="full"):
    """Each pair -> two items (original order and A/B swapped). gold_letter = letter of the plausible story."""
    items = []
    for d in data:
        for swap in (0, 1):
            order = [0, 1] if not swap else [1, 0]  # order[k] = story index shown at position k (A=0, B=1)
            gold_letter = "AB"[order.index(d["label"])]
            if mode in ("full", "rf"):
                tmpl = FULL_TEMPLATE if mode == "full" else RF_TEMPLATE
                prompt = tmpl.format(story_a=number(d["stories"][order[0]]),
                                     story_b=number(d["stories"][order[1]]), att_lines=ATT_LINES)
            elif mode == "diff":
                k = [t for t, (a, b) in enumerate(zip(*d["stories"])) if a != b][0]
                prompt = DIFF_TEMPLATE.format(sent_a=d["stories"][order[0]][k], sent_b=d["stories"][order[1]][k])
            else:
                raise ValueError(mode)
            items.append(dict(example_id=d["example_id"], swap=swap, gold_letter=gold_letter, prompt=prompt))
    return items


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def split_thinking(text):
    """Return (thinking, answer). Handles Qwen <think> and Gemma channel markers."""
    if "</think>" in text:
        t, a = text.rsplit("</think>", 1)
        return t.replace("<think>", ""), a
    m = re.search(r"<\|channel\>thought(.*?)<channel\|>", text, re.S)
    if m:
        return m.group(1), text[m.end():]
    return "", text


def extract_json(text):
    """Last parseable top-level {...} object in text, or None."""
    text = re.sub(r"```(?:json)?", "", text)
    cands = []
    depth, start = 0, None
    for k, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = k
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                cands.append(text[start:k + 1])
    for c in reversed(cands):
        for s in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


NEG_WORDS = {"not", "no", "non", "un"}


def norm_value(att, v):
    """Map a free-text value to 0/1 for a binary attribute (None if unrecognised)."""
    if not isinstance(v, str) or att not in ADJ:
        return None
    v = v.lower().strip().replace("_", " ").replace("-", " ")
    neg, pos = ADJ[att]
    if v == neg:
        return 0
    if v == pos:
        return 1
    negated = re.search(r"\b(not|no longer|isn't|is not)\b", v) is not None
    # "not open" -> 0, "not broken" -> 1
    if negated and neg in v:
        return 1
    if negated and pos in v:
        return 0
    if neg in v.replace(" ", "") or neg in v:
        return 0
    if pos in v:
        return 1
    return None


def well_formed(obj):
    """Format check used by the RL format reward: JSON with all three fields and the right shapes."""
    if not isinstance(obj, dict):
        return False
    if obj.get("plausible") not in ("A", "B"):
        return False
    c = obj.get("conflict")
    if not (isinstance(c, list) and len(c) == 2 and all(isinstance(x, int) for x in c)):
        return False
    s = obj.get("state")
    return isinstance(s, dict) and all(k in s for k in ("entity", "attribute", "after_i", "needed_by_j"))


def normalize_rf(obj):
    """Reasoning-first JSON -> the answer-first shape used by score(); keeps the stated conflict story."""
    if not isinstance(obj, dict):
        return obj
    c = obj.get("conflict")
    out = dict(obj)
    if isinstance(c, dict):
        out["conflict"] = [c.get("i"), c.get("j")]
        out["conflict_story"] = c.get("story")
    return out


def well_formed_rf(obj):
    """Check field presence and types in the optional explanation-first format."""
    if not isinstance(obj, dict) or obj.get("plausible") not in ("A", "B"):
        return False
    c = obj.get("conflict")
    if not (isinstance(c, dict) and c.get("story") in ("A", "B")
            and isinstance(c.get("i"), int) and isinstance(c.get("j"), int)):
        return False
    s = obj.get("state")
    return isinstance(s, dict) and all(k in s for k in ("entity", "attribute", "after_i", "needed_by_j"))


def rf_extras(item, ex, obj):
    """Extra metrics for the reasoning-first format (obj already normalized).

    j_right:        stated j is the j of some gold conflict pair (location of the break)
    i_right_given_j: among j_right, the stated i also forms a gold pair
    self_consistent: the stated conflict story is the one NOT answered as plausible
    """
    r = dict(j_right=0, i_right=0, self_consistent=0)
    if not isinstance(obj, dict):
        return r
    try:
        i, j = int(obj["conflict"][0]) - 1, int(obj["conflict"][1]) - 1
    except Exception:
        i = j = None
    pairs = [tuple(p) for p in ex["confl_pairs"]]
    r["j_right"] = int(j is not None and j in [b for _, b in pairs])
    r["i_right"] = int(r["j_right"] and (i, j) in pairs)
    cs, pl = obj.get("conflict_story"), obj.get("plausible")
    r["self_consistent"] = int(cs in ("A", "B") and pl in ("A", "B") and cs != pl)
    return r


def entity_match(pred, gold):
    if not isinstance(pred, str) or not pred.strip():
        return False
    p = pred.lower().strip()
    g = gold.lower().strip()
    return head(p) == head(g) or g in p or p in g


def state_match(pred_state, golds, strict):
    if not isinstance(pred_state, dict):
        return False
    att = str(pred_state.get("attribute", "")).strip().lower()
    for g in golds:
        if att != g["attribute"]:
            continue
        if not strict:
            return True
        if not entity_match(pred_state.get("entity"), g["entity"]):
            continue
        if g["attribute"] not in ADJ:  # location changes: TRIP gives no pre/post values, entity+attribute only
            return True
        ok = True
        for key in ("after_i", "needed_by_j"):
            if g[key] is None:
                continue
            if norm_value(att, pred_state.get(key)) != ADJ[att].index(g[key]):
                ok = False
        if ok:
            return True
    return False


def score(item, ex, obj):
    """item: built item; ex: data example; obj: parsed JSON (or None). Returns dict of 0/1 metrics."""
    r = dict(parsed=obj is not None, accuracy=0, consistency=0, verif_lenient=0, verif_strict=0)
    if obj is None or str(obj.get("plausible", "")).strip().upper() != item["gold_letter"]:
        return r
    r["accuracy"] = 1
    c = obj.get("conflict")
    try:
        i, j = int(c[0]) - 1, int(c[1]) - 1
    except Exception:
        return r
    if (i, j) not in [tuple(p) for p in ex["confl_pairs"]]:
        return r
    r["consistency"] = 1
    g = ex["gold_states"][f"{i}-{j}"]
    golds = g["contra"] or g["nondefault"]
    r["verif_lenient"] = int(state_match(obj.get("state"), golds, strict=False))
    r["verif_strict"] = int(state_match(obj.get("state"), golds, strict=True))
    return r
