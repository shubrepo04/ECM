"""
Component 3 of 4: Selection and Crossover Router

Implements the decision table from ECM paper section 3.1 exactly:

  CM clearly superior to SM      -> Selection: CM survives
  SM clearly superior to CM      -> Selection: SM replaces CM
  Both have distinct value       -> Crossover: best elements merged
  CM and SM are equivalent       -> Selection: CM survives

"Clearly superior" needs an operationalized threshold since the paper
does not specify a numeric one. We use a configurable margin: if one
side's overall fitness score exceeds the other's by more than
SUPERIORITY_MARGIN points (on the 0-10 scale), that side is "clearly
superior." Otherwise, if both sides score reasonably well, we treat them
as complementary and trigger crossover. If both score low and are close
together, we call it equivalent and keep CM. This threshold choice is a
methodological decision of this implementation, not a claim from the
paper, and is documented here so it can be scrutinized or tuned.
"""

from dataclasses import dataclass
from .types import MemoryState
from .fitness import evaluate_fitness
from .crossover import crossover

SUPERIORITY_MARGIN = 1.5   # overall-score gap that counts as "clearly superior"
EQUIVALENCE_GAP = 0.5      # overall-score gap below which we call CM/SM "equivalent"


@dataclass
class RouterDecision:
    operation: str          # "selection_cm" | "selection_sm" | "crossover"
    cm_overall: float
    sm_overall: float
    reasoning: str


def route(cm: MemoryState, sm: MemoryState, next_session_index: int) -> tuple[MemoryState, RouterDecision]:
    cm_fitness, sm_fitness, reasoning = evaluate_fitness(cm, sm)
    cm.fitness = cm_fitness
    sm.fitness = sm_fitness

    cm_overall = cm_fitness.overall
    sm_overall = sm_fitness.overall
    gap = sm_overall - cm_overall

    if gap >= SUPERIORITY_MARGIN:
        decision = RouterDecision("selection_sm", cm_overall, sm_overall, reasoning)
        new_cm = MemoryState(content=sm.content, session_index=next_session_index, topics=sm.topics)
        return new_cm, decision

    if -gap >= SUPERIORITY_MARGIN:
        decision = RouterDecision("selection_cm", cm_overall, sm_overall, reasoning)
        new_cm = MemoryState(content=cm.content, session_index=next_session_index, topics=cm.topics)
        return new_cm, decision

    if abs(gap) <= EQUIVALENCE_GAP and cm_overall < 3.0 and sm_overall < 3.0:
        decision = RouterDecision("selection_cm", cm_overall, sm_overall, reasoning)
        new_cm = MemoryState(content=cm.content, session_index=next_session_index, topics=cm.topics)
        return new_cm, decision

    decision = RouterDecision("crossover", cm_overall, sm_overall, reasoning)
    new_cm = crossover(cm, sm, next_session_index)
    return new_cm, decision
