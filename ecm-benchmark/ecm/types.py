"""
Shared data types for the ECM benchmark project.

These types are used by ECM itself and by every baseline (append-only,
rolling summary, conflict resolution) so that all systems are evaluated
through the exact same harness.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FitnessVector:
    """
    Scores a memory state across the four dimensions defined in the ECM paper:
    accuracy, completeness, recency, utility. Each score is 0 to 10.
    """
    accuracy: float
    completeness: float
    recency: float
    utility: float

    @property
    def overall(self) -> float:
        return (self.accuracy + self.completeness + self.recency + self.utility) / 4.0

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "recency": self.recency,
            "utility": self.utility,
            "overall": self.overall,
        }


@dataclass
class MemoryState:
    """
    A single memory representation at a point in time.
    `content` is the canonical memory text itself (what gets fed to the
    reader model at question-answering time).
    `topics` is an optional list of (topic_label, text_segment) pairs used
    by ECM's crossover engine for topic-level merging. Other baselines can
    leave this empty since they do not need topic-level granularity.
    """
    content: str
    session_index: int
    topics: list[tuple[str, str]] = field(default_factory=list)
    fitness: Optional[FitnessVector] = None

    def size_chars(self) -> int:
        return len(self.content)
