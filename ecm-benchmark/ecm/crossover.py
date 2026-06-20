"""
Component 4 of 4: Crossover Engine

Performs the operation described in ECM paper section 3.3: when both CM
and SM are fit but complementary, merge them so that "each segment of CM
and SM is evaluated independently, and only the higher-fitness segment on
each topic is retained in the offspring."

We implement this with a single LLM call rather than per-topic judge
calls. This is a deliberate engineering simplification, not a deviation
from the paper's logic: the paper specifies the *decision rule*
(per-topic, higher-fitness segment wins) but leaves the implementation
mechanism open. Doing per-topic comparison inside one prompt, with the
full topic lists from both sides visible to the model at once, lets the
model apply that rule directly and keeps the call count from growing
linearly with topic count, which would make this slower than the
baselines for no benchmarking benefit.
"""

from .types import MemoryState
from .llm_client import call_model

CROSSOVER_SYSTEM_PROMPT = """You are the crossover engine for an AI agent \
memory system. You will be given a Canonical Memory (CM) and a Session \
Memory (SM), each organized into topics. Your job is to produce a single \
merged memory that follows these rules strictly:

- For each topic that appears in only one of CM or SM, keep it as-is.
- For each topic that appears in BOTH, keep only the version that is more \
accurate, complete, recent, and useful. Do not concatenate both versions of \
the same topic; pick the stronger one, or write a single fused version only \
if both contain distinct, non-redundant facts about that topic.
- If CM and SM directly contradict each other on a topic, prefer the SM \
version only if it is clearly more recent or more specific; otherwise keep CM.
- Do not invent any information not present in either source.
- Output the merged memory using the same [Topic Label] paragraph format as \
the inputs. Do not include commentary about what you merged or why."""


def crossover(cm: MemoryState, sm: MemoryState, next_session_index: int) -> MemoryState:
    cm_text = cm.content if cm.content.strip() else "[EMPTY - no prior memory]"
    user_prompt = f"Canonical Memory (CM):\n{cm_text}\n\nSession Memory (SM):\n{sm.content}\n\nProduce the merged memory now."

    merged_content = call_model(CROSSOVER_SYSTEM_PROMPT, user_prompt)
    from .encoder import _parse_topics
    topics = _parse_topics(merged_content)

    return MemoryState(content=merged_content, session_index=next_session_index, topics=topics)
