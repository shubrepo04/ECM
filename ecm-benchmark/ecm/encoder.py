"""
Component 1 of 4: Memory Encoder

Converts raw session interactions (a list of user/assistant turns) into a
structured Session Memory (SM), per ECM paper section 5. The paper allows
this to be "a simple LLM summarization prompt or a more sophisticated
knowledge extraction pipeline" -- we implement the simple version here
since the paper does not mandate a specific extraction architecture, and
a simple version keeps the variable we are actually testing (the
selection/crossover logic) isolated from confounding extraction quality.

FIX (post-diagnosis): the original prompt told the model to "be concise"
with no instruction to retain temporal information. In practice this
caused the model to strip relative time references ("last Saturday",
"two months ago") when folding a fact into a topic paragraph, which
silently breaks every LongMemEval temporal-reasoning question, since
ordering two events requires knowing when each one happened, not just
that it happened. Two changes fix this:

  1. The encoder now requires an explicit [when: ...] tag on any fact
     that has ANY time reference in the source text, relative or absolute.
  2. The encoder is passed the session's real calendar date (from
     LongMemEval's haystack_dates field) so it can convert a relative
     reference like "two months ago" into an actual anchored date
     (e.g. "two months before 2024-03-15" or, if it can compute it, an
     explicit resolved date) rather than leaving it as a dangling
     relative phrase that's meaningless once separated from the session
     it was said in.
"""

from .types import MemoryState
from .llm_client import call_model

ENCODER_SYSTEM_PROMPT = """You are a memory encoder for an AI agent. You will \
be given the date this session took place on, plus the turns from that \
session. Extract the key facts, preferences, decisions, and knowledge from \
this session into a concise, topic-organized memory.

Rules:
- Write each distinct fact or topic as its own short paragraph.
- Prefix each paragraph with a topic label in brackets, e.g. [User preference], \
[Project fact], [Decision made].
- CRITICAL: If a fact involves ANY time reference, relative or absolute \
("last Saturday", "two months ago", "in March", "yesterday", "next week"), \
you MUST preserve it. Add a [when: ...] tag inside that same paragraph \
stating the resolved date or date range, calculated using the session date \
provided. For example, if the session date is 2024-05-10 and the user says \
"I attended a workshop last Saturday," output something like: [Learning] \
Attended the Effective Time Management workshop. [when: 2024-05-04 (last \
Saturday relative to session date 2024-05-10)]
- Never drop a time reference for the sake of brevity. Temporal information \
is exactly as important as the fact itself, since later questions may ask \
which of two events happened first.
- Do not include greetings, filler, or meta-commentary about the conversation.
- Do not speculate beyond what is stated in the session.
- Be concise on everything EXCEPT time references, which must always be kept."""


def encode_session(turns: list[dict], session_index: int, session_date: str = "") -> MemoryState:
    """
    turns: list of {"role": "user"/"assistant", "content": str}, matching
    the LongMemEval haystack_sessions turn format exactly.
    session_date: the real calendar date this session occurred on, from
    LongMemEval's haystack_dates field (e.g. "2024-05-10"). Pass this
    whenever it's available; without it, the encoder can still preserve
    relative time phrases verbatim, but can't resolve them to an actual
    date, which weakens (though doesn't eliminate) temporal-reasoning
    performance versus having the anchor date.
    """
    transcript = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in turns)
    date_line = f"Session date: {session_date}\n\n" if session_date else "Session date: unknown\n\n"
    user_prompt = f"{date_line}Session transcript:\n\n{transcript}\n\nExtract the session memory now."

    content = call_model(ENCODER_SYSTEM_PROMPT, user_prompt)
    topics = _parse_topics(content)

    return MemoryState(content=content, session_index=session_index, topics=topics)


def _parse_topics(content: str) -> list[tuple[str, str]]:
    """
    Splits encoder output into (topic_label, text) pairs based on the
    [Label] prefix convention requested in the system prompt. Falls back
    to a single ("General", content) topic if no labels are found, so
    downstream code never has to special-case an empty topic list.
    """
    import re

    pattern = re.compile(r"\[([^\]]+)\]\s*(.*?)(?=\n\[|\Z)", re.DOTALL)
    matches = pattern.findall(content)
    if not matches:
        return [("General", content.strip())]
    return [(label.strip(), text.strip()) for label, text in matches if text.strip()]
