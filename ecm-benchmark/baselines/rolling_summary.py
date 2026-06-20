"""
Baseline 2: Rolling summarization.

Per ECM paper section 1: "Periodic compression of memory into a summary.
Reduces size but is inherently lossy and biased toward recent content."

Implementation: after each new session, the existing summary and the new
session content are both fed to the model with an instruction to produce
a single updated summary. Unlike ECM's crossover, there is no fitness
evaluation step and no per-topic comparison; the model is simply asked to
summarize old-summary-plus-new-content together, which is the standard
rolling-summary pattern and is exactly what the paper describes as
"inherently lossy and biased toward recent content" since the model has
no instruction to preserve high-value older material that isn't
top-of-mind in the new session.
"""

from ecm.types import MemoryState
from ecm.encoder import encode_session
from ecm.llm_client import call_model

ROLLING_SUMMARY_SYSTEM_PROMPT = """You are maintaining a rolling summary of \
an ongoing conversation history. You will be given the current summary and \
new session content. Produce an updated summary that incorporates the new \
information. Keep the summary concise - do not let it grow without bound. \
Prioritize the most recent and most important information."""


def process_sessions(sessions: list[list[dict]], session_dates: list[str] | None = None) -> tuple[MemoryState, list[int]]:
    summary = ""
    sizes = []

    if session_dates is None:
        session_dates = ["" for _ in sessions]

    for i, turns in enumerate(sessions):
        sm = encode_session(turns, session_index=i, session_date=session_dates[i])
        if not summary.strip():
            summary = sm.content
        else:
            user_prompt = f"Current summary:\n{summary}\n\nNew session content:\n{sm.content}\n\nProduce the updated summary."
            summary = call_model(ROLLING_SUMMARY_SYSTEM_PROMPT, user_prompt)
        sizes.append(len(summary))

    final = MemoryState(content=summary, session_index=len(sessions) - 1)
    return final, sizes
