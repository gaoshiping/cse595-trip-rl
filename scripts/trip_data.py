"""TRIP Cloze loading + gold state extraction (from the original www_2s_new.json, which keeps state annotations)."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = os.path.join(ROOT, "data/orig/www_2s_new.json")

ATTS = ['h_location', 'conscious', 'wearing', 'h_wet', 'hygiene', 'location', 'exist', 'clean', 'power',
        'functional', 'pieces', 'wet', 'open', 'temperature', 'solid', 'contain', 'running', 'moveable',
        'mixed', 'edible']
DEFAULT = {'h_location': 0, 'conscious': 2, 'wearing': 0, 'h_wet': 0, 'hygiene': 0, 'location': 0, 'exist': 2,
           'clean': 0, 'power': 0, 'functional': 2, 'pieces': 0, 'wet': 0, 'open': 0, 'temperature': 0, 'solid': 0,
           'contain': 0, 'running': 0, 'moveable': 2, 'mixed': 0, 'edible': 0}
# code -> (pre, post); -1 unknown, 0 false, 1 true   (official ann.py)
CODE = {0: (-1, -1), 1: (0, 0), 2: (1, 1), 3: (1, 0), 4: (0, 1), 5: (-1, 0), 6: (-1, 1), 7: (0, -1), 8: (1, -1)}
ADJ = {'conscious': ('unconscious', 'conscious'), 'wearing': ('undressed', 'dressed'), 'h_wet': ('dry', 'wet'),
       'hygiene': ('dirty', 'clean'), 'exist': ('nonexistent', 'existent'), 'clean': ('dirty', 'clean'),
       'power': ('unpowered', 'powered'), 'functional': ('broken', 'functional'), 'pieces': ('whole', 'in pieces'),
       'wet': ('dry', 'wet'), 'open': ('closed', 'open'), 'temperature': ('cold', 'hot'), 'solid': ('fluid', 'solid'),
       'contain': ('empty', 'occupied'), 'running': ('turned off', 'turned on'), 'moveable': ('stuck', 'moveable'),
       'mixed': ('separated', 'mixed'), 'edible': ('inedible', 'edible')}
LOC_CHANGE = {'h_location': {1: 'disappears', 2: 'moves somewhere new'},
              'location': {1: 'disappears', 2: 'is picked up', 3: 'is put down', 4: 'is put on', 5: 'is removed',
                           6: 'is put into a container', 7: 'is taken out of a container', 8: 'moved somewhere new'}}
SPLIT = {"train": "train", "dev": "dev", "test": "test"}


def head(e):
    return e.lower().strip().split()[-1] if e.strip() else ""


def gold_states(story, i, j):
    """Gold states for conflict pair (i, j) (0-based) in the implausible story.

    Returns (contra, nondefault):
      contra: list of dicts where effect(i) and precondition(j) are both known and differ -> the actual conflict.
      nondefault: all non-default (effect at i) or (precondition at j) states, used when contra is empty
                  (e.g. location changes, which have no pre/post values in TRIP).
    """
    S = story["states"]
    si = S[i] if i < len(S) else {}
    sj = S[j] if j < len(S) else {}
    # entity names drift across sentences ("pizza" vs "hot pizza"); key on the head noun
    ents, names = {}, {}
    for a in ATTS:
        for k, st in ((0, si), (1, sj)):
            for e, v in st.get(a, []):
                h = head(e)
                ents.setdefault((h, a), [DEFAULT[a], DEFAULT[a]])[k] = v
                names.setdefault((h, a), e)
    contra, nondef = [], []
    for (h, a), (vi, vj) in ents.items():
        e = names[(h, a)]
        if a in LOC_CHANGE:
            if vi != DEFAULT[a] or vj != DEFAULT[a]:
                nondef.append(dict(entity=e, attribute=a, after_i=LOC_CHANGE[a].get(vi), needed_by_j=LOC_CHANGE[a].get(vj)))
            continue
        post_i, pre_j = CODE[vi][1], CODE[vj][0]
        rec = dict(entity=e, attribute=a,
                   after_i=ADJ[a][post_i] if post_i >= 0 else None,
                   needed_by_j=ADJ[a][pre_j] if pre_j >= 0 else None)
        if post_i >= 0 and pre_j >= 0 and post_i != pre_j:
            contra.append(rec)
        if vi != DEFAULT[a] or vj != DEFAULT[a]:
            nondef.append(rec)
    return contra, nondef


def load(split):
    """split in {train, dev, test}. Returns list of pair examples with gold info."""
    if not os.path.isfile(ORIG):
        raise FileNotFoundError(
            f"TRIP data not found at {ORIG}. Run: python scripts/download_data.py")
    with open(ORIG, encoding="utf-8") as source:
        W = json.load(source)[0][SPLIT[split]]
    out = []
    for ex in W:
        imp = ex["stories"][1 - ex["label"]]
        assert not imp["plausible"] and ex["stories"][ex["label"]]["plausible"]
        pairs = [tuple(p) for p in ex["confl_pairs"]]
        gold = {}
        for (i, j) in pairs:
            c, n = gold_states(imp, i, j)
            gold[f"{i}-{j}"] = {"contra": c, "nondefault": n}
        out.append(dict(example_id=ex["example_id"], label=ex["label"],
                        stories=[s["sentences"] for s in ex["stories"]],
                        breakpoint=ex["breakpoint"], confl_pairs=pairs, gold_states=gold))
    return out


if __name__ == "__main__":
    import collections
    for sp in ["train", "dev", "test"]:
        D = load(sp)
        npair = sum(len(d["confl_pairs"]) for d in D)
        has_c = sum(any(g["contra"] for g in d["gold_states"].values()) for d in D)
        has_any = sum(any(g["contra"] or g["nondefault"] for g in d["gold_states"].values()) for d in D)
        diff_one = sum(sum(a != b for a, b in zip(*d["stories"])) == 1 and len(d["stories"][0]) == len(d["stories"][1]) for d in D)
        atts = collections.Counter(g["attribute"] for d in D for v in d["gold_states"].values() for g in v["contra"])
        print(sp, len(D), "pairs", npair, "ex_with_contra", has_c, "ex_with_any_state", has_any, "differ_by_1_sent", diff_one)
        print("  contra attrs", atts.most_common())
    d = load("dev")[0]
    print(json.dumps(d, indent=1)[:2500])
