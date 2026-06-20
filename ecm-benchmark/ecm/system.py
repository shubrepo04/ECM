"""
The full ECM system. Wires together all four components from the paper's
section 5 implementation roadmap:

  1. Memory Encoder    (encoder.py)
  2. Fitness Evaluator (fitness.py)
  3. Selection/Crossover Router (router.py)
  4. Crossover Engine  (crossover.py, invoked inside router.py)

process_sessions() is the single entry point the benchmark runner calls.
It takes a list of raw sessions (LongMemEval haystack_sessions format) and
returns the final canonical memory plus a per-session decision log, so the
benchmark can report not just the end result but *why* ECM made each call.
"""

from dataclasses import dataclass
from .types import MemoryState
from .encoder import encode_session
from .router import route, RouterDecision


@dataclass
class ECMRunLog:
    decisions: list[RouterDecision]
    cm_sizes_over_time: list[int]


def process_sessions(sessions: list[list[dict]], session_dates: list[str] | None = None) -> tuple[MemoryState, ECMRunLog]:
    cm = MemoryState(content="", session_index=-1)
    decisions = []
    sizes = []

    if session_dates is None:
        session_dates = ["" for _ in sessions]

    for i, turns in enumerate(sessions):
        sm = encode_session(turns, session_index=i, session_date=session_dates[i])
        cm, decision = route(cm, sm, next_session_index=i)
        decisions.append(decision)
        sizes.append(cm.size_chars())

    return cm, ECMRunLog(decisions=decisions, cm_sizes_over_time=sizes)
