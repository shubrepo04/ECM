"""
Loads LongMemEval data in the exact schema documented in the official
repo README (xiaowu0162/LongMemEval):

  question_id, question_type, question, answer, question_date,
  haystack_session_ids, haystack_dates, haystack_sessions,
  answer_session_ids

Download the files first with:

  mkdir -p data/longmemeval
  cd data/longmemeval
  wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
  wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

We default to the oracle file for benchmarking: it contains only the
evidence sessions per question rather than the full 40-to-500 session
haystack, which keeps API costs bounded while still exercising the exact
same memory-update logic. The harness works unmodified against the larger
_s or _m files if you want the full difficulty level; it will just make
more model calls per question.
"""

import json
from dataclasses import dataclass


@dataclass
class LongMemEvalInstance:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    haystack_sessions: list[list[dict]]
    haystack_dates: list[str]
    answer_session_ids: list[str]
    is_abstention: bool


def load_longmemeval(path: str, limit: int | None = None) -> list[LongMemEvalInstance]:
    with open(path, "r") as f:
        raw = json.load(f)

    instances = []
    for item in raw:
        sessions = item["haystack_sessions"]
        # haystack_dates is a required field per the official schema, but we
        # guard with a same-length empty fallback in case a malformed file
        # is missing it, rather than letting a KeyError kill the whole run
        # over one bad record.
        dates = item.get("haystack_dates", ["" for _ in sessions])

        instances.append(LongMemEvalInstance(
            question_id=item["question_id"],
            question_type=item["question_type"],
            question=item["question"],
            answer=item["answer"],
            question_date=item["question_date"],
            haystack_sessions=sessions,
            haystack_dates=dates,
            answer_session_ids=item.get("answer_session_ids", []),
            is_abstention=item["question_id"].endswith("_abs"),
        ))
        if limit and len(instances) >= limit:
            break

    return instances
