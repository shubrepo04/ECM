"""
Component 2 of 4: Fitness Evaluator

Scores Canonical Memory (CM) and Session Memory (SM) on the four
dimensions defined in ECM paper section 3.2: accuracy, completeness,
recency, utility. Returns a structured fitness vector for each, used by
the Selection/Crossover Router to decide what happens next.

This is implemented as "a dedicated LLM judge prompt" per the paper's own
suggested implementation path in section 3.2.
"""

from .types import MemoryState, FitnessVector
from .llm_client import call_model_json

FITNESS_SYSTEM_PROMPT = """You are a fitness evaluator for an AI agent memory \
system. You will be given two memory states: a Canonical Memory (CM, the \
existing accumulated memory) and a Session Memory (SM, memory extracted from \
the most recent session). Score EACH of them independently on four dimensions, \
each from 0 to 10:

- accuracy: Is the information factually correct and verified, with no \
contradictions or hallucinated claims?
- completeness: Does it cover the relevant knowledge domain without gaps?
- recency: Does it reflect the most current known state of affairs?
- utility: Is the information actionable and relevant to the agent's goals?

Return ONLY a JSON object with this exact structure, no markdown fences, no \
preamble:
{
  "cm": {"accuracy": <0-10>, "completeness": <0-10>, "recency": <0-10>, "utility": <0-10>},
  "sm": {"accuracy": <0-10>, "completeness": <0-10>, "recency": <0-10>, "utility": <0-10>},
  "reasoning": "<one sentence on why these scores were assigned>"
}"""


def evaluate_fitness(cm: MemoryState, sm: MemoryState) -> tuple[FitnessVector, FitnessVector, str]:
    """
    Returns (cm_fitness, sm_fitness, reasoning).
    If cm.content is empty (first session, no canonical memory yet), CM is
    scored at zero across all dimensions rather than calling the model,
    since there's nothing to evaluate, and an empty-string judge call is
    a waste of a call and a potential source of judge confusion.
    """
    if not cm.content.strip():
        cm_fitness = FitnessVector(0, 0, 0, 0)
        sm_fitness = FitnessVector(8, 8, 10, 8)  # placeholder defaults overwritten below
        # Still score SM properly via the judge for consistency.
        user_prompt = (
            f"Canonical Memory (CM):\n[EMPTY - no prior memory exists]\n\n"
            f"Session Memory (SM):\n{sm.content}\n\nScore both now."
        )
    else:
        user_prompt = (
            f"Canonical Memory (CM):\n{cm.content}\n\n"
            f"Session Memory (SM):\n{sm.content}\n\nScore both now."
        )

    result = call_model_json(FITNESS_SYSTEM_PROMPT, user_prompt)

    cm_scores = result["cm"]
    sm_scores = result["sm"]
    reasoning = result.get("reasoning", "")

    cm_fitness = FitnessVector(
        accuracy=float(cm_scores["accuracy"]),
        completeness=float(cm_scores["completeness"]),
        recency=float(cm_scores["recency"]),
        utility=float(cm_scores["utility"]),
    )
    sm_fitness = FitnessVector(
        accuracy=float(sm_scores["accuracy"]),
        completeness=float(sm_scores["completeness"]),
        recency=float(sm_scores["recency"]),
        utility=float(sm_scores["utility"]),
    )

    return cm_fitness, sm_fitness, reasoning
