"""
After running the official LongMemEval evaluate_qa.py on each system's
hypotheses file, this script reads the resulting .log files (which the
official script annotates with an "autoeval_label" field per line, per
the LongMemEval README) and aggregates accuracy by question_type into one
comparison table across all four memory systems.

This produces the exact kind of table your paper currently lacks: real
numbers, not illustrative ones.

Usage:
  python scripts/aggregate_results.py \
      --logs ecm=results/ecm_hypotheses.jsonl.log \
             append_only=results/append_only_hypotheses.jsonl.log \
             rolling_summary=results/rolling_summary_hypotheses.jsonl.log \
             conflict_resolution=results/conflict_resolution_hypotheses.jsonl.log \
      --data data/longmemeval/longmemeval_oracle.json
"""

import argparse
import json
import os
from collections import defaultdict


def load_log(log_path: str) -> dict:
    """
    Returns {question_id: autoeval_label (bool)}
    """
    labels = {}
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            labels[rec["question_id"]] = bool(rec.get("autoeval_label", False))
    return labels


def load_question_types(data_path: str) -> dict:
    with open(data_path, "r") as f:
        raw = json.load(f)
    return {item["question_id"]: item["question_type"] for item in raw}


def aggregate(labels: dict, question_types: dict) -> dict:
    by_type = defaultdict(lambda: [0, 0])  # type -> [correct, total]
    for qid, correct in labels.items():
        qtype = question_types.get(qid, "unknown")
        by_type[qtype][1] += 1
        if correct:
            by_type[qtype][0] += 1

    summary = {}
    total_correct, total_count = 0, 0
    for qtype, (correct, total) in by_type.items():
        summary[qtype] = round(100 * correct / total, 1) if total else None
        total_correct += correct
        total_count += total
    summary["OVERALL"] = round(100 * total_correct / total_count, 1) if total_count else None
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", required=True, help="system_name=path/to/log pairs")
    parser.add_argument("--data", required=True, help="Path to the original LongMemEval json (for question_type lookup)")
    parser.add_argument("--out", default="results/comparison_table.md")
    args = parser.parse_args()

    question_types = load_question_types(args.data)

    system_summaries = {}
    for pair in args.logs:
        name, path = pair.split("=", 1)
        if not os.path.exists(path):
            print(f"WARNING: log file not found for {name}: {path} -- skipping")
            continue
        labels = load_log(path)
        system_summaries[name] = aggregate(labels, question_types)

    all_types = sorted({t for s in system_summaries.values() for t in s.keys() if t != "OVERALL"})
    all_types.append("OVERALL")

    header = "| Question Type | " + " | ".join(system_summaries.keys()) + " |"
    sep = "|---|" + "---|" * len(system_summaries)
    rows = []
    for qtype in all_types:
        row = f"| {qtype} | " + " | ".join(
            f"{system_summaries[s].get(qtype, '-')}%" if system_summaries[s].get(qtype) is not None else "-"
            for s in system_summaries
        ) + " |"
        rows.append(row)

    table = "\n".join([header, sep] + rows)
    print(table)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("# ECM Benchmark Results\n\n")
        f.write("Accuracy (%) by LongMemEval question type, per memory system.\n\n")
        f.write(table + "\n")

    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
