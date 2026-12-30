"""Exclude training questions matching held-out questions under ROUGE-L F1."""

import argparse
import json
import re
from pathlib import Path


def tokens(question):
    words = tuple(re.findall(r"\w+", question.casefold()))
    if not words:
        raise ValueError("Empty question")
    return words


def index(words):
    bits = {}
    for i, word in enumerate(words):
        bits[word] = bits.get(word, 0) | (1 << i)
    return len(words), bits


def overlaps(candidate, references):
    # Bit-parallel LCS. The length bound skips pairs that cannot exceed 0.85.
    for n, bits in references:
        threshold = 85 * (len(candidate) + n)
        if 200 * min(n, len(candidate)) <= threshold:
            continue
        state = 0
        for word in candidate:
            union = bits.get(word, 0) | state
            state = union & ~(union - ((state << 1) | 1))
        if 200 * state.bit_count() > threshold:
            return True
    return False


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            obj = json.loads(line)
            for item in obj.get("qas", [obj]):
                q = item.get("qa", item)["question"]
                if "qas" in obj:
                    yield tokens(q), dict(obj, qas=[item])
                else:
                    yield tokens(q), obj


def deduplicate(train, held_out, output):
    known = {q for path in held_out for q, _ in records(path)}
    if not known:
        raise ValueError("No held-out questions")
    references = [index(q) for q in known]
    kept = dropped = 0
    with output.open("x", encoding="utf-8") as sink:
        for candidate, obj in records(train):
            if candidate in known or overlaps(candidate, references):
                dropped += 1
                continue
            sink.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1
    return {"kept": kept, "dropped": dropped}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("held_out", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(deduplicate(args.train, args.held_out, args.output)))
