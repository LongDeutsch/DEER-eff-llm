"""Split each data/<name>/test.jsonl into rq3/<name>/{train,test}.jsonl.

The files under data/ are the full released sets (only test.jsonl exists).
This writes a deterministic partition and leaves those files untouched.
"""

import argparse
import json
import random
from pathlib import Path


def split_lines(lines, train_ratio, seed):
    order = list(range(len(lines)))
    random.Random(seed).shuffle(order)
    n_train = int(round(len(lines) * train_ratio))
    if len(lines) >= 2:
        n_train = min(max(n_train, 1), len(lines) - 1)
    train_idx = set(order[:n_train])
    train, test = [], []
    for i, line in enumerate(lines):
        (train if i in train_idx else test).append(line)
    return train, test


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(line if line.endswith("\n") else line + "\n")
    return rows


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Make a train/test split for every dataset in data/.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./rq3_calibration_only/rq3")
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of folder names. Default: all.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.train_ratio < 1:
        raise SystemExit("--train_ratio must be between 0 and 1")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    names = args.datasets or sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    summary = {"seed": args.seed, "train_ratio": args.train_ratio, "datasets": {}}

    for name in names:
        src = data_dir / name / "test.jsonl"
        if not src.exists():
            print(f"skip {name}: {src} not found")
            continue
        lines = read_jsonl(src)
        train, test = split_lines(lines, args.train_ratio, args.seed)
        write_jsonl(out_dir / name / "train.jsonl", train)
        write_jsonl(out_dir / name / "test.jsonl", test)
        summary["datasets"][name] = {"source": len(lines), "train": len(train), "test": len(test)}
        print(f"{name}: {len(lines)} -> train {len(train)}, test {len(test)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
