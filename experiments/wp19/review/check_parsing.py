"""Reviewer check: re-parse raw VLM replies independently and compare with the stored
description files; count example-name copying in raw text and parsed fields.

Usage: uv run python experiments/wp19/review/check_parsing.py
"""
import json
import re
from collections import Counter
from pathlib import Path

R = Path("/home/linus/memes-revised/experiments/WP-19")
OUT = R / "review"
OPUS = Path("/home/linus/memes-revised/experiments/WP-04/sample-001/stage1/descriptions.json")


def load_raw(p):
    d = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            d[r["id"]] = r
    return d


def my_parse(c):
    """Return (obj, how): how in strict / fenced / extracted / brace_appended / fail."""
    s = c.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    how = "strict"
    if m:
        s, how = m.group(1), "fenced"
    try:
        return json.loads(s), how
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        try:
            return json.loads(s[i:j + 1]), "extracted"
        except Exception:
            pass
    try:
        return json.loads(s[max(i, 0):].rstrip().rstrip(",") + "}"), "brace_appended"
    except Exception:
        return None, "fail"


res = {}
for tag in ("qwen3vl8b", "qwen3vl8bfp8", "qwen3vl4b", "qwen3vl8bfp8_v2"):
    raw = load_raw(R / f"raw/{tag}_full.jsonl")
    retry = load_raw(R / f"raw/{tag}_retry.jsonl")
    stored = {d["id"]: d for d in json.loads((R / f"descriptions_{tag}.json").read_text())}
    hows = Counter()
    brace_ids = []
    for i, r in raw.items():
        obj, how = my_parse(r.get("content") or "")
        if r.get("finish_reason") == "length":
            how = "truncated:" + how
        hows[how] += 1
        if how == "brace_appended":
            brace_ids.append(i)
    # would the repair have changed the stored v1 file? (repair added after v1 files were written)
    fixable_but_error = [i for i in brace_ids if stored.get(i, {}).get("error")]
    # where stored came from retry (sampled decoding) rather than greedy first pass
    from_retry = []
    for i, d in stored.items():
        if d.get("error"):
            continue
        obj, how = my_parse(raw[i].get("content") or "")
        first_ok = isinstance(obj, dict) and obj.get("premise") == d.get("premise") and obj.get("referents") == d.get("referents")
        if not first_ok:
            from_retry.append(i)
    # brace-appended content: does the last char before EOS look like the end of the premise value?
    tails = Counter((raw[i]["content"].rstrip()[-2:]) for i in brace_ids)
    res[tag] = {"first_pass_parse": dict(hows), "n_brace_appended": len(brace_ids),
                "brace_appended_but_stored_as_error": fixable_but_error,
                "stored_entries_not_from_greedy_first_pass": len(from_retry),
                "stored_errors": sum(1 for d in stored.values() if d.get("error")),
                "brace_tail_chars": dict(tails.most_common(5))}

# example-name copying: counts in template / referents / premise / raw text
NAMES = ["Ice Bucket Challenge", "Drake Hotline Bling", "Surprised Pikachu", "Distracted Boyfriend", "Two Buttons"]
opus = {d["id"]: d for d in json.loads(OPUS.read_text())}
srcs = {"opus": opus}
for tag in ("qwen3vl8b", "qwen3vl8bfp8", "qwen3vl8bfp8_v2"):
    srcs[tag] = {d["id"]: d for d in json.loads((R / f"descriptions_{tag}.json").read_text())}
cop = {}
for name in NAMES:
    pat = re.compile(re.escape(name), re.I)
    row = {}
    for s, dd in srcs.items():
        row[s] = {f: sorted(i for i, d in dd.items() if not d.get("error") and pat.search(
            json.dumps(d.get(f), ensure_ascii=False))) for f in ("template", "referents", "premise")}
        row[s]["any_field_n"] = len({i for f in ("template", "referents", "premise") for i in row[s][f]})
    for tag in ("qwen3vl8bfp8", "qwen3vl8bfp8_v2"):
        raw = load_raw(R / f"raw/{tag}_full.jsonl")
        row[tag]["raw_reply_n"] = sum(1 for r in raw.values() if pat.search(r.get("content") or ""))
    cop[name] = row
# for the images the v2 run calls "Distracted Boyfriend" / "Ice Bucket Challenge", what did v1 and Opus say?
cross = {}
for name in ("Distracted Boyfriend", "Ice Bucket Challenge", "Two Buttons"):
    ids = sorted({i for f in ("template", "referents", "premise") for i in cop[name]["qwen3vl8bfp8_v2"][f]})
    cross[name] = {i: {"v2_template": srcs["qwen3vl8bfp8_v2"][i].get("template"),
                       "v2_referents": srcs["qwen3vl8bfp8_v2"][i].get("referents"),
                       "v1fp8_template": srcs["qwen3vl8bfp8"][i].get("template"),
                       "opus_template": opus[i].get("template"), "opus_referents": opus[i].get("referents")}
                   for i in ids}
out = {"parsing": res, "copying_counts": {n: {s: {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}
                                              for s, r in row.items()} for n, row in cop.items()},
       "copying_cross": cross}
OUT.mkdir(exist_ok=True)
(OUT / "check_parsing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out["parsing"], indent=1))
print(json.dumps(out["copying_counts"], indent=1))
for n, d in cross.items():
    print("==", n)
    for i, v in d.items():
        print(i, v)
