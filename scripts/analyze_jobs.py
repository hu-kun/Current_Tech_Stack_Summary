"""Offline analysis and held-out evaluation. Full sources and labels never enter the public file."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from context_model import (VERSION, ENCODER, REVISION, KINDS, TOOLS, VOCAB, mentions,
                           fingerprint, sources, packet, predictions)


def score(expected, observed):
    tp = len(expected & observed)
    return dict(actual=len(expected), predicted=len(observed), correct=tp,
                precision=round(tp/len(observed), 4) if observed else None,
                recall=round(tp/len(expected), 4) if expected else None,
                f1=round(2*tp/(len(expected)+len(observed)), 4) if expected or observed else None)


def validate(jobs, samples, records):
    if set(records) - {str(j["id"]) for j in jobs}:
        raise ValueError("Out of snapshot label")
    employers, hashes, families = {}, {}, {}
    for j in jobs:
        row = records.get(str(j["id"]))
        if not row:
            continue
        split = row["split"]
        if split not in {"test", "train"} or row["digest"] != j["digest"]:
            raise ValueError("Unknown split or stale annotation")
        normalized = re.sub(r"\W+", "", j["title"].casefold())
        for index, key in [(employers, j["company"].casefold()), (hashes, j["digest"]),
                           (families, (j["board"], normalized))]:
            if index.setdefault(key, split) != split:
                raise ValueError("Train/test overlap")
        for m, label in zip(samples[j["id"]], row["labels"], strict=True):
            if label["kind"] not in KINDS or any(m[k] != label[k] for k in ("start", "end", "skill")):
                raise ValueError("Annotation does not match candidates")
    if set(employers.values()) != {"train", "test"}:
        raise ValueError("Missing split")


def grouped(items):
    result = {}
    for item in items:
        skill, kind = item["skill"], item["kind"]
        order = ["required", "preferred", "duty", "example", "uncertain", "other"]
        if skill not in result or order.index(kind) < order.index(result[skill]):
            result[skill] = kind
    return result


def evaluate(jobs, results, records, root):
    truth, model, baseline, confusion, differences = set(), set(), set(), Counter(), []
    for j in jobs:
        uid = j["id"]
        ref = records.get(str(uid))
        if not ref or ref["split"] != "test":
            continue
        for item, p in zip(ref["labels"], results[uid], strict=True):
            a, b = item["kind"], p["kind"]
            confusion[a, b] += 1
            if a != b:
                differences.append(dict(id=uid, expected=a, **p))
        truth.update((uid, s, k) for s, k in grouped(ref["labels"]).items())
        model.update((uid, s, k) for s, k in grouped(results[uid]).items())
        baseline.update((uid, s, "required") for s in j["mentions"])
    (root/"disagreements.json").write_text(json.dumps(differences, indent=2))
    def only(data, kind):
        return {r for r in data if r[2] == kind}
    return dict(splits=dict(Counter(r["split"] for r in records.values())),
                test_mentions=sum(confusion.values()),
                confusion={a:{b:confusion[a,b] for b in [*KINDS, "uncertain"]} for a in KINDS},
                by_kind={k:score(only(truth, k), only(model, k)) for k in KINDS},
                baseline=score(only(truth, "required"), baseline))


def summarize(j, matches):
    counts = grouped(matches)
    for m in matches:
        word = j["text"][m["start"]:m["end"]]
        if not TOOLS[m["skill"]].fullmatch(word) or j["text"].splitlines()[m["line"]-1] != m["evidence"]:
            raise ValueError("Ungrounded prediction")
    claims = []
    for skill, kind in sorted(counts.items()):
        best = max((m for m in matches if m["skill"] == skill and m["kind"] == kind), key=lambda m:m["score"])
        claim = {k:best[k] for k in ("skill", "kind", "line", "start", "end")}
        claim["choice_cue"] = bool(re.search(r"\bor\b|\bone of\b|\beither\b", best["evidence"], re.I))
        claims.append(claim)
    return dict(id=j["id"], digest=j["digest"], observed=j["observed"], claims=claims)


def build(catalog, root, dest):
    jobs = sources(catalog, root/"docs")
    samples = {j["id"]: list(mentions(j["text"])) for j in jobs}
    annotations = (root/"labels.json").read_text()
    records = json.loads(annotations)["records"]
    validate(jobs, samples, records)
    results = predictions(jobs, samples, records, root)
    report = evaluate(jobs, results, records, root)
    (root/"predictions.json").write_text(json.dumps(results))
    rows = [summarize(j, results[j["id"]]) for j in jobs]
    output = dict(version=VERSION, encoder=ENCODER, revision=REVISION,
                  vocabulary=fingerprint(VOCAB.read_text()), annotations=fingerprint(annotations),
                  weights=sha256((root/"weights.npy").read_bytes()).hexdigest(),
                  catalog=fingerprint(catalog.read_text()), evaluation=report,
                  tools=sorted(TOOLS), mentions=sum(map(len, samples.values())), jobs=rows)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, separators=(",", ":"))+"\n")
    tmp.replace(dest)
    print(report)
    print(Counter(c["kind"] for row in rows for c in row["claims"]))
    print("Jobs with candidates", sum(bool(row["claims"]) for row in rows),
          "with requirements", sum(any(c["kind"] == "required" for c in row["claims"]) for row in rows))


if __name__ == "__main__":
    action, catalog, root = sys.argv[1:4]
    if Path(root).resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("Use a private directory outside the release checkout")
    if action == "packet":
        packet(sources(Path(catalog), Path(root)/"docs"), Path(root)/"blind")
    elif action == "build":
        build(Path(catalog), Path(root), Path(sys.argv[4]))
    else:
        raise ValueError("Use packet or build")
