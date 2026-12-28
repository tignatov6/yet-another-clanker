"""Aggregate results/summary.jsonl into a Markdown table."""
import argparse
import json


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def table(rows):
    cols = ["tag", "arch", "horizon", "hidden", "layers", "epochs", "params",
            "mae_num", "persist_mae_num", "acc_btn", "persist_acc_btn",
            "f1_btn", "seconds"]
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if v is None:
                v = ""
            elif isinstance(v, float):
                v = f"{v:.4f}"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.jsonl")
    ap.add_argument("--out", default="results/SWEEP.md")
    args = ap.parse_args()
    rows = load(args.summary)
    rows.sort(key=lambda r: (r.get("horizon", 0), r.get("mae_num", 1e9)))
    md = "# Sweep results\n\n" + table(rows) + "\n"
    with open(args.out, "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
