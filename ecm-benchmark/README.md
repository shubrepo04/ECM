# ECM Benchmark

A working implementation of **Evolutionary Crossover Memory (ECM)** benchmarked
against three baseline memory architectures on the official **LongMemEval**
benchmark (Wu et al., 2024, ICLR 2025).

This repository accompanies the paper "Evolutionary Crossover Memory (ECM): A
Genetic Selection and Fusion Framework for Long-Term Memory in Agentic AI
Systems" (Shukla, 2026). It exists to answer the question the original paper
left open: does ECM actually outperform existing memory approaches, or is it
only a theoretical proposal?

## What is implemented

Four memory systems, each built from the same Memory Encoder so that the
comparison isolates the actual variable under test (the selection/crossover
logic), not extraction quality:

| System | File | What it does |
|---|---|---|
| ECM | ecm/system.py | Fitness-evaluates CM vs SM each session, then selects or crosses over per the paper's decision table |
| Append-only | baselines/append_only.py | Concatenates every session's memory, nothing discarded |
| Rolling summary | baselines/rolling_summary.py | Re-summarizes old summary plus new session each time |
| Conflict resolution | baselines/conflict_resolution.py | Recency-wins rule on any topic conflict |

ECM itself is built from the four components specified in the paper's section 5:

- ecm/encoder.py - Memory Encoder
- ecm/fitness.py - Fitness Evaluator (scores accuracy, completeness, recency, utility)
- ecm/router.py - Selection and Crossover Router (the decision table from section 3.1)
- ecm/crossover.py - Crossover Engine (topic-level fitness-aware merge from section 3.3)

## What is NOT yet implemented

- The mutation operator (paper section 3.4, explicitly marked as an optional
  future extension in the paper itself).
- Per-topic individual fitness scoring inside crossover. The current
  crossover engine applies the per-topic-higher-fitness-wins rule via a single
  prompt that sees both full topic lists at once, rather than scoring each
  topic pair separately. This is documented as an engineering simplification
  in ecm/crossover.py, not a silent deviation.
- Multi-agent ECM (paper section 7, future work).

## Known fixes applied after initial testing

**Temporal anchor loss in the encoder (fixed).** Initial real-data testing
on a LongMemEval temporal-reasoning question revealed that `ecm/encoder.py`
was stripping relative time references ("last Saturday", "two months ago")
when condensing a session into topic-labeled facts. The instruction to "be
concise" had no carve-out for temporal information, so the model treated
date references as droppable detail. This silently broke every
temporal-reasoning question (one of LongMemEval's five core question
types), since determining which of two events happened first requires
knowing *when* each one happened, not just that it happened.

The fix has two parts:
1. `data/loader.py` now captures `haystack_dates` from the source data
   (it was documented but never actually read before).
2. `ecm/encoder.py`'s prompt now requires a `[when: ...]` tag on any fact
   with a time reference, and receives the session's real calendar date
   so it can resolve relative phrases ("two months ago") into anchored
   dates rather than leaving them as meaningless fragments once separated
   from the session they were said in.

All three baselines and the router test harness were updated to thread
`session_dates` through consistently, so the comparison stays fair, every
system gets access to the same date information.

This was diagnosed by running `scripts/inspect_question.py` against the
two real questions from an early test run and tracing exactly where the
webinar/workshop ordering fact was lost (it was lost at encoding, not at
selection or crossover).

## Honest methodological note on the router thresholds

The paper's decision table says "clearly superior" and "equivalent" without
giving numeric thresholds. ecm/router.py operationalizes this with a
configurable margin (SUPERIORITY_MARGIN = 1.5 on a 0 to 10 scale). This is
this implementation's choice, not a claim from the paper. If you want to test
sensitivity to this threshold, it's the first thing to vary.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
export GROQ_API_KEY=your-groq-key-here
```

Get a free Groq API key at https://console.groq.com (sign in, then create
a key under API Keys). Groq's free tier is rate-limited per minute, so if
you see rate-limit errors during a benchmark run, slow down with the
`--sleep` flag on `run_benchmark.py`.

The model used by default is `llama-3.3-70b-versatile`, set in
`ecm/llm_client.py`. You can change `DEFAULT_MODEL` there to any other
model Groq hosts.

### Get the LongMemEval data

```bash
mkdir -p data/longmemeval
cd data/longmemeval
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
cd ../..
```

We default to longmemeval_oracle.json for development and initial runs: it
contains only the evidence sessions per question, not the full 40 to 500
session haystack, which keeps API cost bounded while still exercising the
real selection/crossover decision logic. Switch to longmemeval_s_cleaned.json
for the full difficulty level once the pipeline is validated.

### Verify the pipeline works before spending API credits

```bash
python scripts/selftest.py
```

This runs the entire pipeline (all four systems plus reader) against mocked
LLM responses. It should print "All structural tests passed" with no API key
required. Run this after any code change, before running the real benchmark.

## Running the benchmark

```bash
export GROQ_API_KEY=your-groq-key-here
python scripts/run_benchmark.py data/longmemeval/longmemeval_oracle.json --limit 20 --system all --results-dir results
```

Start with --limit 20 (or smaller) to sanity check real output and estimate
cost before scaling up. Each instance makes multiple model calls per system
(one per session for encoding, one for fitness eval, possibly one for
crossover, plus one for the final answer), so cost scales with both --limit
and the number of sessions per instance.

This produces, per system, in results/:
- {system}_hypotheses.jsonl - the question_id/hypothesis pairs in the exact
  format the official evaluator requires
- {system}_metadata.json - per-instance bookkeeping (memory size over time,
  router decisions for ECM, errors if any)

## Getting real, externally defined accuracy numbers

Do not trust a self-graded metric for this. Use the benchmark's own official
evaluation script, which is what every other system reports against:

```bash
git clone https://github.com/xiaowu0162/LongMemEval.git
cd LongMemEval
conda create -n longmemeval-lite python=3.9
conda activate longmemeval-lite
pip install -r requirements-lite.txt

export OPENAI_API_KEY=...
cd src/evaluation
python3 evaluate_qa.py gpt-4o /path/to/results/ecm_hypotheses.jsonl /path/to/data/longmemeval_oracle.json
```

Repeat for each system's hypotheses file. This produces a .log file per run
with an autoeval_label field per question.

## Building the comparison table

```bash
python scripts/aggregate_results.py --logs ecm=results/ecm_hypotheses.jsonl.log append_only=results/append_only_hypotheses.jsonl.log rolling_summary=results/rolling_summary_hypotheses.jsonl.log conflict_resolution=results/conflict_resolution_hypotheses.jsonl.log --data data/longmemeval/longmemeval_oracle.json
```

This writes results/comparison_table.md with accuracy broken down by the five
LongMemEval question types (information extraction, multi-session reasoning,
temporal reasoning, knowledge updates, abstention) for every system. That
table is what belongs in the paper, once it has been generated from a real
run rather than asserted.

## Reproducibility and what this does and does not prove

- A win for ECM on a small --limit sample is a pilot result, not a proof.
  Scale up the sample size before drawing firm conclusions.
- All four systems use the same encoder, same reader, and same underlying
  model (Groq's llama-3.3-70b-versatile by default). This isolates memory
  management logic as the variable under test. It does NOT control for
  prompt engineering quality of each baseline's prompts, which were
  written to faithfully match the paper's description of each baseline
  but could plausibly be tuned further in either direction.
- Cost and latency are not yet measured here. ECM makes more model calls per
  session than append-only (encode plus fitness eval, sometimes plus
  crossover) so any accuracy gain should be reported alongside that cost, not
  in isolation.

## Citation

If referencing the ECM framework itself, cite the original paper:

Shukla, S. (2026). Evolutionary Crossover Memory (ECM): A Genetic Selection
and Fusion Framework for Long-Term Memory in Agentic AI Systems.

If referencing LongMemEval:

```bibtex
@article{wu2024longmemeval,
      title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
      author={Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
      year={2024},
      eprint={2410.10813},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2410.10813},
}
```
