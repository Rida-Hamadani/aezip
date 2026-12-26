#!/usr/bin/env python3
"""Round trips and archive sizes for independent files."""
import argparse, csv, gzip, json, subprocess, tempfile
from pathlib import Path
from zipfile import ZipFile
from corpus import data, fetch, spec

groups = ["fresh", "calgary", "rfc", "languages"]
pairs = {"cases": ("local", "aezip"), "byte": ("ten", "ae"),
         "control": ("table", "aezip"), "ppm": ("ppm", "aezip")}

def code(inputs, model, plain=False, table=False):
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, body in enumerate(inputs):
            src = Path(tmp) / str(i)
            src.write_bytes(body)
            paths.append((src, src.with_suffix(".aez"), src.with_suffix(".out")))

        # Decode in reverse order to catch state leaking between files.
        enc = [p for a, b, _ in paths for p in (a, b)]
        dec = [p for _, b, c in reversed(paths) for p in (b, c)]
        flags = ["-p"] if plain else []
        flags += ["-t" if table else "-m", model]
        subprocess.run(["./aezip", "c", *flags, "--", *enc], check=True)
        subprocess.run(["./aezip", "d", "-m", model, "--", *dec], check=True)
        for i, (_, _, out) in enumerate(paths):
            if out.read_bytes() != inputs[i]:
                raise ValueError(f"Round trip failed on file {i}")
        return [arc.read_bytes() for _, arc, _ in paths]

def check(model, table):
    text = Path("src/main.c").read_bytes()
    inputs = [text, b"", b"\xff", bytes(range(256)) * 3, text]
    modes = [("-",), (model,), ("-", True), (model, True)]
    if table:
        modes.extend([(table, True, True), (table, False, True)])
    for mode in modes:
        arcs = code(inputs, *mode)
        if arcs[0] != arcs[-1]:
            raise ValueError("File order changed the archive")
    print(f"{len(modes) * len(inputs)} round trips passed")

def report(group, n, size, a, b, names):
    print(f"{group:10}  {n:6,} files  {size:13,} bytes  "
          f"{names[0]} {a:11,}  {names[1]} {b:11,}  saved {100 * (1 - b / a):6.2f}%",
          flush=True)

def measure(inputs, names, args):
    modes = {"ppm": ("-", True), "local": ("-",), "aezip": (args.model,),
             "ten": (args.table, True, True), "ae": (args.model, True),
             "table": (args.table, False, True), "full": (args.compare,)}
    return [sum(map(len, code(inputs, *modes[name]))) for name in names]

def heldout(args, names):
    with ZipFile(data / "heldout.zip") as z:
        if args.action == "heldout":
            z.extractall("work/heldout")
            print(f"{len(z.namelist())} files in work/heldout")
            return
        for group in groups if args.group == "all" else [args.group]:
            inputs = [z.read(p) for p in z.namelist() if p.startswith(group + "/")]
            a, b = measure(inputs, names, args)
            report(group, len(inputs), sum(map(len, inputs)), a, b, names)

def opinions(args, names):
    with gzip.open(data / "cases.csv.gz", "rt") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if args.action == "results":
        for x, y in pairs.values():
            size, a, b = [sum(r[k] for r in rows) for k in ("input", x, y)]
            report("opinions", len(rows), size, a, b, (x, y))
        return

    n = args.n
    if not 1 <= n <= len(rows):
        raise ValueError(f"Choose between 1 and {len(rows)} opinions")
    if args.compare:
        # Use the midpoint of each equal-sized slice of the original list.
        rows = [rows[(2 * i + 1) * len(rows) // (2 * n)] for i in range(n)]
    path = fetch(Path("work"), spec["cases"])
    a = b = size = 0
    with gzip.open(path) as f:
        lines = enumerate(f, 1)
        for start in range(0, n, 256):
            inputs = []
            for row in rows[start:min(start + 256, n)]:
                raw = next(line for i, line in lines if i == row["line"])
                body = json.loads(raw)["text"].encode("utf-8")
                if len(body) != row["input"]:
                    raise ValueError(row["line"])
                inputs.append(body)
            x, y = measure(inputs, names, args)
            a += x
            b += y
            size += sum(map(len, inputs))
            print(f"Checked {start + len(inputs):,}/{n:,}", flush=True)
    report("opinions", n, size, a, b, names)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "heldout", "benchmark", "results", *pairs])
    parser.add_argument("--group", choices=groups + ["all"], default="rfc")
    parser.add_argument("--model", default="aezip.bin")
    parser.add_argument("--table")
    parser.add_argument("--compare")
    parser.add_argument("-n", type=int, default=16)
    args = parser.parse_args()
    names = ("aezip", "full") if args.compare else pairs.get(args.action, pairs["cases"])
    if args.action == "check":
        check(args.model, args.table)
    elif args.action in ("heldout", "benchmark"):
        heldout(args, names)
    else:
        args.table = args.table or "work/fit/ten.bin"
        opinions(args, names)
