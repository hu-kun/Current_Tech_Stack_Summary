"""Skill Lab's offline context classifier. No network or provider calls."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from enrich_recent import tech
from freeze_jobs import fingerprint
from techstack.recent import load_catalog
from techstack.skill_vocabulary import load_skill_vocabulary

VERSION = "minilm-context-v1"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {"onnx/model_qint8_arm64.onnx": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
         "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"}
KINDS = ["required", "preferred", "duty", "example", "other"]
VOCAB = Path("evaluation/skill_vocabulary.yaml")
TOOLS = dict(tech)
TOOLS.update({
    "PostgreSQL": re.compile(r"\bPostgres(?:ql)?\b", re.I),
    "Kubernetes": re.compile(r"\b(?:Kubernetes|K8s)\b", re.I),
    "Go": re.compile(r"\b(?:Golang|Go)(?![- ](?:to|beyond|above|forward|out|live|getter|through|deeper))\b"),
})
HEADERS = [
    ("preferred", r"preferred|nice.to.have|bonus|extra credit|stand out|a plus|desired|ideally|additional qualifications"),
    ("required", r"requirements|qualifications|what (?:we.+looking|you.+bring|you.+need|it takes|makes you)|about you|who you are|your (?:experience|background|skills|expertise)|must.have|minimum|what we expect|you have|you bring|you.+fit if|skills and experience"),
    ("duty", r"responsibilities|the role|the opportunity|what you.+do|what you.+work|what you.+build|your impact|day.to.day|you will|you.ll|the job|your mission"),
    ("other", r"benefits|compensation|about us|our team|our company|salary|our stack|tech stack|our mission|perks|equal opportunity|pay range|who we are"),
]


def sources(catalog, root):
    vocab = load_skill_vocabulary(VOCAB)
    if any(s.lower() not in vocab for s in TOOLS):
        raise ValueError("Unregistered tool")
    jobs = load_catalog(catalog)["jobs"]
    for j in jobs:
        doc = json.loads((root / f'{j["id"]}.json').read_text())
        if (any(doc[k] != j[k] for k in ("url", "id", "board"))
                or not doc["text"] or fingerprint(doc["text"]) != doc["digest"]):
            raise ValueError("Mismatched frozen document")
        j.update(doc)
    return jobs


def mentions(text):
    section, offset = "unknown", 0
    for number, line in enumerate(text.split("\n"), 1):
        if len(line) <= 85 and not line.startswith("- ") and not line.endswith("."):
            for name, pattern in HEADERS:
                if re.search(pattern, line, re.I):
                    section = name
                    break
        hits = sorted((m.start(), m.end(), name) for name, pattern in TOOLS.items()
                      for m in pattern.finditer(line))
        for start, end, skill in hits:
            yield dict(skill=skill, line=number, start=offset+start, end=offset+end,
                       section=section, evidence=line, pos=start, stop=end)
        offset += len(line)+1


def packet(jobs, directory):
    """Blind documents for source-level labeling. No predictions or tool highlights."""
    directory.mkdir(parents=True, exist_ok=True)
    old_ids = {int(r["id"]) for r in json.loads(Path("config/us_positions.json").read_text())}
    pool = sorted((j for j in jobs if j["id"] not in old_ids), key=lambda j: fingerprint(str(j["id"])))
    used, selected = set(), {}
    for split, sizes in [("test", [5,5,2,2,2,2,2]), ("train", [6,9,3,3,3,3,3])]:
        for family, count in zip(["Data engineering", "AI and research", "Software engineering",
                                  "Data science and analytics", "Cloud and infrastructure",
                                  "Security", "Solutions engineering"], sizes, strict=True):
            for j in pool:
                if j["family"] == family and j["company"].casefold() not in used and j["digest"] not in used:
                    selected[j["id"]] = split
                    used.update([j["company"].casefold(), j["digest"]])
                    count -= 1
                    if count == 0:
                        break
            if count:
                raise ValueError("Insufficient distinct employers")
    for split in ["train", "test", "remaining"]:
        with (directory / f"{split}.jsonl").open("w") as f:
            for j in jobs:
                if selected.get(j["id"], "remaining") == split:
                    f.write(json.dumps(dict(id=j["id"], company=j["company"], title=j["title"],
                        digest=j["digest"], url=j["url"], lines=j["text"].splitlines(),
                        labels=None), ensure_ascii=False)+"\n")
    return selected


def encode(sentences, model_dir, cache):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for name, expected in FILES.items():
        if sha256((model_dir / Path(name).name).read_bytes()).hexdigest() != expected:
            raise ValueError("Invalid encoder artifact")
    ordered = sorted(set(sentences), key=lambda s: (len(s), s))
    key = fingerprint(json.dumps([VERSION, FILES, ordered]))
    path = cache / (key+".npy")
    if path.exists():
        matrix = np.load(path, allow_pickle=False)
    else:
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=128)
        tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        session = ort.InferenceSession(str(model_dir / "model_qint8_arm64.onnx"), opts,
                                       providers=["CPUExecutionProvider"])
        batches = []
        for start in range(0, len(ordered), 32):
            batch = tokenizer.encode_batch(ordered[start:start+32])
            mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
            hidden = session.run(None, dict(input_ids=np.array([x.ids for x in batch], dtype=np.int64),
                                             token_type_ids=np.zeros_like(mask), attention_mask=mask))[0]
            vector = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            batches.append(vector / np.maximum(1e-9, np.linalg.norm(vector, axis=1, keepdims=True)))
        matrix = np.vstack(batches)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, matrix)
        tmp.replace(path)
    if matrix.shape != (len(ordered), 384) or not np.isfinite(matrix).all():
        raise ValueError("Invalid encoder cache")
    vectors = dict(zip(ordered, matrix))
    return np.stack([vectors[s] for s in sentences])


def context(m):
    line, i, j = m["evidence"], m["pos"], m["stop"]
    left = re.split(r";|[.!?]\s+", line[:i])[-1][-210:]
    right = re.split(r";|[.!?]\s+", line[j:])[0][:180]
    # Keep the target in the context window even in very long paragraphs.
    return f'{m["section"]}. {left} [MASK] {right}'


def features(m):
    section = m["section"]
    line, i, j = m["evidence"], m["pos"], m["stop"]
    left = re.split(r";|[.!?]\s+", line[:i])[-1]
    right = re.split(r";|[.!?]\s+", line[j:])[0]
    nearby = left[-100:]+" "+right[:80]
    def has(pattern, value):
        return int(bool(re.search(pattern, value, re.I)))
    example = has(r"\be\.g\.?,?|\b(?:such as|for example|like|examples? include)\b", left[-85:].split(")")[-1])
    prefer = has(r"(?:preferably|ideally)\s*$", left[-38:]) or has(
        r"preferred|bonus|nice.to.have|a (?:big |strong )?plus|desirable|advantageous|helpful", right[:65])
    return [float(section == k) for k in [*KINDS, "unknown"]] + [
        2*example, 2*prefer, has(r"experience|expertise|familiar|knowledge|proficien|fluency|skill|years?", nearby),
        has(r"\b(?:required|must|need to|minimum|ability to|you have)\b", nearby),
        has(r"^(?:build|implement|create|develop|design|maintain|deliver|collaborate|lead|own|use|work|write|manage|partner|scale|support|drive|improve|integrate)\b", line.lstrip("- ")),
        int(line.startswith("-")), int(len(line) > 350), int(i == 0), int(line[i:j].islower()),
        has(r"employment|accommodations|pay range|our (?:mission|values)|applicants|compensation|diversity|we believe", line),
        has(r"\b(?:or|either|one of)\b", nearby), int("(" in left.split(")")[-1]), 1.0]


def softmax(logits):
    e = np.exp(logits-logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train(x, y):
    """Full-batch multinomial logistic regression, deterministic zero initialization."""
    if set(y) != set(range(len(KINDS))):
        raise ValueError("Training must cover all classes")
    truth = np.eye(len(KINDS))[y]
    w = np.zeros((x.shape[1], len(KINDS)))
    for _ in range(600):
        grad = x.T @ (softmax(x @ w) - truth)/len(y) + .004*w
        w -= .45*grad
    return w


def predictions(jobs, samples, labels, root):
    lines = [m for j in jobs for m in samples[j["id"]]]
    vectors = encode([context(m) for m in lines], root/"model", root)
    x = np.column_stack((vectors*2, [features(m) for m in lines]))
    train_idx, y = [], []
    result = defaultdict(list)
    k = 0
    for j in jobs:
        annotation = labels.get(str(j["id"]))
        for i, m in enumerate(samples[j["id"]]):
            if annotation and annotation["split"] == "train":
                train_idx.append(k)
                y.append(KINDS.index(annotation["labels"][i]["kind"]))
            k += 1
    weights = train(x[train_idx], y)
    np.save(root/"weights.npy", weights)
    probs = iter(softmax(x @ weights))
    for j in jobs:
        for m in samples[j["id"]]:
            p = next(probs)
            ranked = np.sort(p)
            kind = KINDS[int(p.argmax())]
            if ranked[-1] < .50 or ranked[-1]-ranked[-2] < .12:
                kind = "uncertain"
            result[j["id"]].append(dict(m, kind=kind, score=round(float(ranked[-1]), 4)))
    return result
