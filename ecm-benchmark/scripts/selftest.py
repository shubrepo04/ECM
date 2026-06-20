"""
Sanity test that exercises the full pipeline (encoder -> fitness ->
router -> crossover, and all three baselines) end to end WITHOUT calling
the real Anthropic API. This catches import errors, signature mismatches,
and data-flow bugs for free, before any benchmark run that costs money.

Run with: python scripts/selftest.py
"""

import os
import sys
import json
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAKE_ENCODER_OUTPUT = "[User preference] User prefers concise answers.\n[Project fact] User works on a rain radar product."
FAKE_FITNESS_JSON = json.dumps({
    "cm": {"accuracy": 6, "completeness": 5, "recency": 4, "utility": 6},
    "sm": {"accuracy": 8, "completeness": 7, "recency": 9, "utility": 8},
    "reasoning": "SM is more recent and complete than CM."
})
FAKE_CROSSOVER_OUTPUT = "[User preference] User prefers concise answers.\n[Project fact] User works on a rain radar product at wetter.com."
FAKE_ANSWER = "The user works on a rain radar product."

CALL_COUNT = {"call_model": 0, "call_model_json": 0}


def fake_call_model(system, user, model="claude-sonnet-4-6", max_tokens=2000, retries=3):
    CALL_COUNT["call_model"] += 1
    if "crossover engine" in system.lower():
        return FAKE_CROSSOVER_OUTPUT
    if "rolling summary" in system.lower() or "maintaining a rolling summary" in system.lower():
        return FAKE_ENCODER_OUTPUT
    if "recency-wins" in system.lower() or "conflict resolution" in system.lower():
        return FAKE_ENCODER_OUTPUT
    if "answering a question" in system.lower():
        return FAKE_ANSWER
    return FAKE_ENCODER_OUTPUT


def fake_call_model_json(system, user, model="claude-sonnet-4-6", max_tokens=2000, retries=3):
    CALL_COUNT["call_model_json"] += 1
    return json.loads(FAKE_FITNESS_JSON)


def run():
    fake_sessions = [
        [{"role": "user", "content": "I work on a rain radar product."},
         {"role": "assistant", "content": "Got it, noted."}],
        [{"role": "user", "content": "Actually it's at wetter.com specifically."},
         {"role": "assistant", "content": "Updated."}],
    ]

    fake_dates = ["2024-05-04", "2024-05-10"]

    with patch("ecm.llm_client.call_model", side_effect=fake_call_model), \
         patch("ecm.llm_client.call_model_json", side_effect=fake_call_model_json), \
         patch("ecm.encoder.call_model", side_effect=fake_call_model), \
         patch("ecm.fitness.call_model_json", side_effect=fake_call_model_json), \
         patch("ecm.crossover.call_model", side_effect=fake_call_model), \
         patch("baselines.rolling_summary.call_model", side_effect=fake_call_model), \
         patch("baselines.conflict_resolution.call_model", side_effect=fake_call_model), \
         patch("scripts.reader.call_model", side_effect=fake_call_model):

        from ecm import system as ecm_system
        from baselines import append_only, rolling_summary, conflict_resolution
        from scripts.reader import answer_question

        print("Testing ECM pipeline...")
        cm, log = ecm_system.process_sessions(fake_sessions, fake_dates)
        assert cm.content, "ECM produced empty canonical memory"
        assert len(log.decisions) == 2, f"Expected 2 router decisions, got {len(log.decisions)}"
        print(f"  OK. Final CM: {cm.content[:80]}...")
        print(f"  Decisions: {[d.operation for d in log.decisions]}")

        print("Testing ECM pipeline with no dates provided (backward compatibility)...")
        cm_nodate, log_nodate = ecm_system.process_sessions(fake_sessions)
        assert cm_nodate.content, "ECM without dates produced empty canonical memory"
        print("  OK. Works without dates too.")

        print("Testing append-only baseline...")
        cm_ao, sizes_ao = append_only.process_sessions(fake_sessions, fake_dates)
        assert cm_ao.content
        assert len(sizes_ao) == 2
        print(f"  OK. Sizes over time: {sizes_ao}")

        print("Testing rolling-summary baseline...")
        cm_rs, sizes_rs = rolling_summary.process_sessions(fake_sessions, fake_dates)
        assert cm_rs.content
        print(f"  OK. Sizes over time: {sizes_rs}")

        print("Testing conflict-resolution baseline...")
        cm_cr, sizes_cr = conflict_resolution.process_sessions(fake_sessions, fake_dates)
        assert cm_cr.content
        print(f"  OK. Sizes over time: {sizes_cr}")

        print("Testing reader...")
        answer = answer_question(cm.content, "What does the user work on?")
        assert answer
        print(f"  OK. Answer: {answer}")

    print(f"\nAll structural tests passed. Mock call counts: {CALL_COUNT}")


if __name__ == "__main__":
    run()
