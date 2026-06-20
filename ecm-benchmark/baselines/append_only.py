"""
Baseline 1: Append-only store.

Per ECM paper section 1: "Every interaction is recorded. Simple but leads
to unbounded growth, redundancy, and retrieval degradation."

Implementation: each session's encoded memory is appended to the
canonical memory, with nothing ever removed or merged. Uses the same
Memory Encoder as ECM so the comparison isolates the selection/crossover
logic as the variable under test, not extraction quality.
"""

from ecm.types import MemoryState
from ecm.encoder import encode_session


def process_sessions(sessions: list[list[dict]], session_dates: list[str] | None = None) -> tuple[MemoryState, list[int]]:
    accumulated = []
    sizes = []

    if session_dates is None:
        session_dates = ["" for _ in sessions]

    for i, turns in enumerate(sessions):
        sm = encode_session(turns, session_index=i, session_date=session_dates[i])
        accumulated.append(f"--- Session {i} ---\n{sm.content}")
        full_content = "\n\n".join(accumulated)
        sizes.append(len(full_content))

    final = MemoryState(content="\n\n".join(accumulated), session_index=len(sessions) - 1)
    return final, sizes
