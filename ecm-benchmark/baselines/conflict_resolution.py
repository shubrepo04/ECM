"""
Baseline 3: Conflict resolution (recency wins).

Per ECM paper section 1: "When new memory contradicts old memory, a rule
such as recency wins determines the survivor. Binary and inflexible."

Implementation: the model is shown the existing memory and the new
session memory, and instructed to apply a strict recency-wins rule on any
topic that conflicts, with no fitness scoring of any kind. Topics that
don't conflict are kept from whichever side has them. This differs from
ECM in exactly the way the paper claims: there is no evaluation of
whether the older information might actually be more accurate or
complete, only whether it's older.
"""

from ecm.types import MemoryState
from ecm.encoder import encode_session
from ecm.llm_client import call_model

CONFLICT_RESOLUTION_SYSTEM_PROMPT = """You are maintaining memory for an AI \
agent using a strict recency-wins conflict resolution rule. You will be \
given the existing memory and new session memory. For any topic that \
appears in both and conflicts, the NEW session memory always wins, \
regardless of which version is more accurate or complete. For topics that \
appear in only one source, keep them as-is. Do not evaluate quality or \
correctness - recency is the only criterion for conflicts. Output the \
merged memory using [Topic Label] paragraph format."""


def process_sessions(sessions: list[list[dict]], session_dates: list[str] | None = None) -> tuple[MemoryState, list[int]]:
    memory = ""
    sizes = []

    if session_dates is None:
        session_dates = ["" for _ in sessions]

    for i, turns in enumerate(sessions):
        sm = encode_session(turns, session_index=i, session_date=session_dates[i])
        if not memory.strip():
            memory = sm.content
        else:
            user_prompt = f"Existing memory:\n{memory}\n\nNew session memory:\n{sm.content}\n\nApply recency-wins and produce the merged memory."
            memory = call_model(CONFLICT_RESOLUTION_SYSTEM_PROMPT, user_prompt)
        sizes.append(len(memory))

    final = MemoryState(content=memory, session_index=len(sessions) - 1)
    return final, sizes
