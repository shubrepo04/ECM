"""
Diagnostic inspector for a single LongMemEval question.

Unlike run_benchmark.py, which only keeps the FINAL memory and a size
count, this script keeps and prints every intermediate artifact for one
question_id, so you can see exactly which of the three checkpoints lost
information:

  1. Raw source session  -> did the fact appear in the original conversation at all?
  2. Encoded Session Memory (per session) -> did the encoder extract it?
  3. Router decision (per session boundary) -> was it kept, replaced, or merged?
  4. Final canonical memory -> does the fact survive to the end?
  5. Reader's answer -> does the reader use it correctly even if present?

Usage:
  export GROQ_API_KEY=your-key-here
  python scripts/inspect_question.py data/longmemeval/longmemeval_oracle.json gpt4_2487a7cb
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_longmemeval
from ecm.types import MemoryState
from ecm.encoder import encode_session
from ecm.router import route
from scripts.reader import answer_question


def find_instance(data_path: str, question_id: str):
    with open(data_path, "r") as f:
        raw = json.load(f)
    for item in raw:
        if item["question_id"] == question_id:
            return item
    return None


def print_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path")
    parser.add_argument("question_id")
    args = parser.parse_args()

    if not os.environ.get("FREELLMAPI_KEY") and not os.environ.get("GROQ_API_KEY"):
        print("ERROR: No LLM backend configured. Set FREELLMAPI_KEY or GROQ_API_KEY.")
        sys.exit(1)

    item = find_instance(args.data_path, args.question_id)
    if item is None:
        print(f"question_id {args.question_id} not found in {args.data_path}")
        sys.exit(1)

    print_section("QUESTION")
    print(item["question"])

    print_section("EXPECTED ANSWER")
    print(item["answer"])

    sessions = item["haystack_sessions"]
    session_ids = item.get("haystack_session_ids", [f"session_{i}" for i in range(len(sessions))])
    session_dates = item.get("haystack_dates", ["" for _ in sessions])
    answer_session_ids = set(item.get("answer_session_ids", []))

    print_section(f"RAW SOURCE SESSIONS ({len(sessions)} total)")
    for i, (sid, turns, sdate) in enumerate(zip(session_ids, sessions, session_dates)):
        marker = " <-- CONTAINS THE ANSWER (per benchmark labeling)" if sid in answer_session_ids else ""
        print(f"\n--- Session {i} (id={sid}, date={sdate}){marker} ---")
        for turn in turns:
            print(f"  {turn['role'].upper()}: {turn['content']}")

    # Now run the ECM pipeline manually, keeping every intermediate artifact.
    cm = MemoryState(content="", session_index=-1)
    print_section("ECM PROCESSING, STEP BY STEP")

    for i, turns in enumerate(sessions):
        print(f"\n--- Session {i} (date={session_dates[i]}) ---")

        sm = encode_session(turns, session_index=i, session_date=session_dates[i])
        print(f"\n[ENCODED SESSION MEMORY for session {i}]")
        print(sm.content)

        cm, decision = route(cm, sm, next_session_index=i)
        print(f"\n[ROUTER DECISION after session {i}]: {decision.operation}")
        print(f"  CM fitness (before this decision): {decision.cm_overall:.1f}/10")
        print(f"  SM fitness (this session):          {decision.sm_overall:.1f}/10")
        print(f"  Reasoning: {decision.reasoning}")

        print(f"\n[CANONICAL MEMORY after session {i}]")
        print(cm.content)

    print_section("FINAL CANONICAL MEMORY (what the reader sees)")
    print(cm.content)

    print_section("DOES THE FINAL MEMORY CONTAIN THE EXPECTED ANSWER TEXT?")
    answer_lower = item["answer"].lower()
    cm_lower = cm.content.lower()
    # crude substring check on key answer words, not a full match, just a signal
    answer_words = [w for w in answer_lower.split() if len(w) > 3]
    found_words = [w for w in answer_words if w in cm_lower]
    print(f"Expected answer: {item['answer']}")
    print(f"Significant words from answer found in final memory: {found_words} out of {answer_words}")

    print_section("READER'S ACTUAL ANSWER")
    hypothesis = answer_question(cm.content, item["question"])
    print(hypothesis)

    print_section("DIAGNOSIS HINT")
    if not found_words:
        print("The key answer content does not appear in the final canonical memory at all.")
        print("Check the ENCODED SESSION MEMORY sections above: if the answer content")
        print("is missing there too (in the session marked as containing the answer),")
        print("the loss happened at ENCODING. If it WAS in the encoded session memory")
        print("but is missing from the final canonical memory, the loss happened at a")
        print("ROUTER DECISION (a selection_sm or selection_cm step discarded it).")
    else:
        print("The key answer content IS present in the final canonical memory.")
        print("If the reader's answer above is still wrong, the loss is happening at")
        print("the READING step, not the memory step. That would point to the reader")
        print("prompt or model failing to use correctly-stored information, not ECM's")
        print("selection/crossover logic.")


if __name__ == "__main__":
    main()
