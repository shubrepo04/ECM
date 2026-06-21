"""
Main benchmark runner.

For each LongMemEval instance:
  1. Feed haystack_sessions through a memory system session-by-session
     (ECM, append-only, rolling-summary, or conflict-resolution).
  2. Take the FINAL canonical memory produced.
  3. Answer the instance's question using only that final memory.
  4. Record {question_id, hypothesis}.

Produces one jsonl file per system in results/, in the exact format
required by the official LongMemEval evaluate_qa.py script. After running
this, evaluate each file with the official script (see README) to get
real, externally-defined accuracy numbers rather than a self-graded
metric.

Usage:
  export GROQ_API_KEY=...
  python scripts/run_benchmark.py data/longmemeval/longmemeval_oracle.json --limit 20 --system all
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_longmemeval
from ecm import system as ecm_system
from baselines import append_only, rolling_summary, conflict_resolution
from scripts.reader import answer_question, write_hypotheses_jsonl

SYSTEMS = {
    "ecm": ecm_system.process_sessions,
    "append_only": append_only.process_sessions,
    "rolling_summary": rolling_summary.process_sessions,
    "conflict_resolution": conflict_resolution.process_sessions,
}


def run_system(system_name: str, instances, results_dir: str, sleep_between_calls: float = 0.0):
    process_fn = SYSTEMS[system_name]
    results = []
    metadata = []

    for idx, inst in enumerate(instances):
        print(f"[{system_name}] {idx + 1}/{len(instances)} :: {inst.question_id} ({inst.question_type})")

        try:
            outcome = process_fn(inst.haystack_sessions, inst.haystack_dates)
            # ecm_system returns (MemoryState, ECMRunLog); baselines return (MemoryState, list[int])
            final_memory = outcome[0]

            hypothesis = answer_question(final_memory.content, inst.question)

            results.append({"question_id": inst.question_id, "hypothesis": hypothesis})
            metadata.append({
                "question_id": inst.question_id,
                "question_type": inst.question_type,
                "is_abstention": inst.is_abstention,
                "final_memory_size_chars": final_memory.size_chars(),
                "n_sessions": len(inst.haystack_sessions),
            })

        except Exception as e:
            print(f"  ERROR on {inst.question_id}: {e}")
            results.append({"question_id": inst.question_id, "hypothesis": "ERROR_DURING_PROCESSING"})
            metadata.append({
                "question_id": inst.question_id,
                "question_type": inst.question_type,
                "is_abstention": inst.is_abstention,
                "error": str(e),
            })

        if sleep_between_calls:
            time.sleep(sleep_between_calls)

    out_jsonl = os.path.join(results_dir, f"{system_name}_hypotheses.jsonl")
    write_hypotheses_jsonl(results, out_jsonl)

    out_meta = os.path.join(results_dir, f"{system_name}_metadata.json")
    with open(out_meta, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[{system_name}] wrote {out_jsonl} and {out_meta}")
    return out_jsonl, out_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", help="Path to a LongMemEval json file (e.g. longmemeval_oracle.json)")
    parser.add_argument("--limit", type=int, default=20, help="Max number of questions to run (keep small to control API cost)")
    parser.add_argument("--system", default="all", choices=list(SYSTEMS.keys()) + ["all"])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between instances, to respect rate limits")
    args = parser.parse_args()

    if not os.environ.get("FREELLMAPI_KEY") and not os.environ.get("GROQ_API_KEY"):
        print("ERROR: No LLM backend configured. Set FREELLMAPI_KEY or GROQ_API_KEY.")
        sys.exit(1)

    os.makedirs(args.results_dir, exist_ok=True)

    print(f"Loading up to {args.limit} instances from {args.data_path} ...")
    instances = load_longmemeval(args.data_path, limit=args.limit)
    print(f"Loaded {len(instances)} instances.")

    systems_to_run = list(SYSTEMS.keys()) if args.system == "all" else [args.system]

    for system_name in systems_to_run:
        run_system(system_name, instances, args.results_dir, sleep_between_calls=args.sleep)

    print("\nDone. Now run the official LongMemEval evaluation script on each hypothesis file:")
    print("  cd LongMemEval/src/evaluation")
    print("  python3 evaluate_qa.py gpt-4o <path_to_hypotheses.jsonl> <path_to_data.json>")


if __name__ == "__main__":
    main()
