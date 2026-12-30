"""Sample citation walks on disk. Keep paper IDs disjoint across data splits."""

import argparse
import json
import random
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

SPLITS = {"test": 1000, "validation": 1000, "train": 28000}
WALKS = 10
STEPS = 30


def index_graph(db, work):
    db.executescript("""
        CREATE TABLE papers(id TEXT PRIMARY KEY, summary TEXT NOT NULL);
        CREATE TABLE edges(src TEXT, dst TEXT, PRIMARY KEY(src,dst)) WITHOUT ROWID;
    """)
    with (work / "paper_summary.jsonl").open(encoding="utf-8") as source:
        for line in source:
            obj = json.loads(line)
            text = "\n".join((obj.get("title") or "", obj.get("abstract") or "")).strip()
            if text and obj.get("id") is not None:
                db.execute("INSERT INTO papers VALUES(?,?)", (str(obj["id"]), text))
    with (work / "citation_triples.txt").open(encoding="utf-8") as source:
        for line in source:
            a, rel, b = line.rstrip("\n").split("\t")
            if rel == "cites" and a != b:
                db.execute(
                    """INSERT OR IGNORE INTO edges SELECT ?,?
                              WHERE EXISTS(SELECT 1 FROM papers WHERE id=?)
                              AND EXISTS(SELECT 1 FROM papers WHERE id=?)""",
                    (a, b, a, b),
                )
    db.executescript("""
        CREATE INDEX incoming ON edges(dst,src);
        CREATE TABLE seeds(seq INTEGER PRIMARY KEY, id TEXT UNIQUE);
        INSERT INTO seeds(id) SELECT src FROM edges UNION SELECT dst FROM edges;
    """)


def walk(root, neighbors, rng):
    # Draw uniformly from distinct neighbors, retaining the original edge direction.
    nodes = {root}
    edges = set()
    for _ in range(WALKS):
        node = root
        for _ in range(STEPS):
            nxt, directions = rng.choice(neighbors(node))
            nodes.add(nxt)
            edges.update(directions)
            node = nxt
    return nodes, edges


def generate(db, output, counts, seed):
    rng = random.Random(seed)
    size = db.execute("SELECT count(*) FROM seeds").fetchone()[0]
    if not size or any(n < 0 for n in counts.values()) or sum(counts.values()) > size:
        raise ValueError("Insufficient eligible nodes or invalid split sizes")
    blocked = set()
    roots = set()

    @lru_cache(maxsize=2048)
    def neighbors(node):
        result = {}
        for a, b in db.execute(
            """SELECT src,dst FROM edges WHERE src=?
                                  UNION ALL SELECT src,dst FROM edges WHERE dst=?""",
            (node, node),
        ):
            other = b if node == a else a
            if other not in blocked:
                result.setdefault(other, []).append((a, b))
        return tuple(result.items())

    for split, count in counts.items():
        neighbors.cache_clear()
        visited = set()
        made = 0
        # Rejection sampling avoids sampling high-degree roots more often.
        rejected = 0
        with (output / f"{split}.jsonl").open("x", encoding="utf-8") as sink:
            while made < count:
                if rejected >= max(10000, 20 * size):
                    raise ValueError(f"Not enough disjoint roots for {split} after {made} graphs")
                root = db.execute(
                    "SELECT id FROM seeds WHERE seq=?", (rng.randint(1, size),)
                ).fetchone()[0]
                if root in roots or root in blocked or not neighbors(root):
                    rejected += 1
                    continue
                roots.add(root)
                nodes, edges = walk(root, neighbors, rng)
                if not nodes.isdisjoint(blocked):
                    raise RuntimeError("Cross-split paper overlap")
                if split != "train":
                    visited.update(nodes)
                entities = {
                    n: {
                        "summary": db.execute(
                            "SELECT summary FROM papers WHERE id=?", (n,)
                        ).fetchone()[0]
                    }
                    for n in sorted(nodes)
                }
                record = {
                    "subgraph_id": root,
                    "split": split,
                    "entities": entities,
                    "properties": {"cites": {"summary": "Directed citation from s to o."}},
                    "edges": [{"s": a, "p": "cites", "o": b} for a, b in sorted(edges)],
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                made += 1
        blocked.update(visited)


def build(work, output, counts, seed):
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "splits"
        stage.mkdir()
        with closing(sqlite3.connect(Path(tmp) / "adj.sqlite3")) as db:
            index_graph(db, work)
            generate(db, stage, counts, seed)
        manifest = dict(seed=seed, splits=counts, walks=WALKS, steps=STEPS)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=Path, default=Path("../KG"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    for name, total in SPLITS.items():
        parser.add_argument("--" + name, type=int, default=total)
    args = parser.parse_args()
    build(
        args.work_dir,
        args.output or args.work_dir / "splits",
        {name: getattr(args, name) for name in SPLITS},
        args.seed,
    )
