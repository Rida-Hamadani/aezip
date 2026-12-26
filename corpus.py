#!/usr/bin/env python3
"""Download the pinned shards and build either training corpus."""
import argparse, gzip, hashlib, json, re, subprocess, unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

data = Path("data")
work = Path("work/corpus")
spec = json.loads((data / "shards.json").read_bytes())

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def fetch(folder, row, source=None):
    path = folder / row["path"]
    part = path.with_suffix(".part")
    if not path.exists():
        source = source or row
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (f"https://huggingface.co/datasets/{source['repository']}/resolve/"
               f"{source['revision']}/{row['path']}")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", part, url], check=True)
    src = path if path.exists() else part
    if src.stat().st_size != row["bytes"] or digest(src) != row["sha256"]:
        raise ValueError(f"Bad download: {src}")
    if src == part:
        part.replace(path)
    return path

def shard(row):
    return fetch(work / "project_gutenberg", row, spec)

def records(path):
    with gzip.open(path) as f:
        for line in f:
            row = json.loads(line)
            yield str(row["id"]), row["text"]

ASCII_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"', "«": '"', "»": '"',
    "—": "--", "―": "--", "–": "-", "‐": "-", "‑": "-", "−": "-",
    "…": "...", "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u2002": " ", "\u2003": " ",
    "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ß": "ss",
    "£": "L", "°": " degrees", "×": "x", "½": "1/2", "¼": "1/4",
})
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG E-?BOOK[^*]*\*\*\*", re.I)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG E-?BOOK", re.I)
JUNK = re.compile(r"produced by|transcriber|proofread|e-?text prepared|updated editions|"
                  r"gutenberg|www\.|http", re.I)

def normalize(text):
    start, end = START.search(text), END.search(text)
    if end:
        text = text[:end.start()]
    if start:
        text = text[start.end():]
    text = unicodedata.normalize("NFKD", text.translate(ASCII_MAP))
    text = text.encode("ascii", "ignore").decode("ascii").replace("\r", "")
    text = re.sub(r"\[(Illustration|Footnote|Sidenote)[^\]]*\]", "", text, flags=re.I)
    lines = []
    for p in re.split(r"\n\s*\n", text.replace("_", "")):
        p = " ".join(p.split())
        if not p or (not lines and JUNK.search(p)) or "project gutenberg" in p.lower():
            continue
        lines.append(p)
    return ("\n".join(lines) + "\n").encode("ascii")

def read_index():
    global books
    books = {}
    pos = 0
    with gzip.open(data / "books.json.gz") as f:
        for key, n, sha in json.load(f):
            books[key] = pos, n, sha
            pos += n

def english(path):
    # The index fixes the book order. Workers write disjoint byte ranges.
    with (work / "english.part").open("r+b") as out:
        for key, text in records(path):
            if key in books:
                pos, n, sha = books[key]
                body = normalize(text)
                if len(body) == n and hashlib.sha256(body).hexdigest() == sha:
                    out.seek(pos)
                    out.write(body)
    return path.name

def full(paths, dest):
    # A null entry holds out the book. Each cut also resets the history,
    # so the counter never learns transitions across removed text.
    with gzip.open(data / "cuts.json.gz") as f:
        cuts = json.load(f)
    with dest.open("wb") as out:
        for path in paths:
            for key, text in records(path):
                spans = cuts.get(key, [])
                if spans is None:
                    continue
                body = text.encode("utf-8")
                pos = 0
                for a, b in spans + [(len(body), len(body))]:
                    if a > pos:
                        out.write(body[pos:a])
                        yield a - pos
                    pos = b
            print(path.name, out.tell(), flush=True)

def build(name, jobs):
    dest = work / (name + ".txt")
    sizes = work / (name + ".sizes")
    if name == "download" or not dest.exists() or not sizes.exists():
        with ThreadPoolExecutor(jobs) as pool:
            paths = list(pool.map(shard, spec["files"]))
        print(f"Verified {len(paths)} Gutenberg shards", flush=True)
        if name == "download":
            return
        part = dest.with_suffix(".part")
        if name == "full":
            lengths = list(full(paths, part))
        else:
            read_index()
            lengths = [n for _, n, _ in books.values()]
            with part.open("wb") as f:
                f.truncate(sum(lengths))
            with ProcessPoolExecutor(jobs, initializer=read_index) as pool:
                for path in pool.map(english, paths):
                    print(path, flush=True)
        sizes.write_text("".join(f"{n}\n" for n in lengths))
        part.replace(dest)
    if digest(dest) != spec[name]["text"] or digest(sizes) != spec[name]["sizes"]:
        raise ValueError(f"Training corpus mismatch: {dest}")
    print(f"{dest}   {dest.stat().st_size:,} bytes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["download", "english", "full"])
    parser.add_argument("-j", type=int, default=4)
    args = parser.parse_args()
    build(args.name, args.j)
