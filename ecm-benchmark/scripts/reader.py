"""
Reader stage: given a question and the FINAL canonical memory produced by
a memory system (ECM or a baseline), generate an answer hypothesis.

This mirrors the "reading" stage in LongMemEval's own three-stage
indexing/retrieval/reading framework, simplified to single-pass reading
since our memory systems already compress the full history into one
canonical text rather than leaving raw sessions to retrieve from.

Output is written in the exact jsonl format the official evaluate_qa.py
script expects: one JSON object per line with "question_id" and
"hypothesis" fields, per the LongMemEval README's "Testing Your System"
section.
"""

import json
from ecm.llm_client import call_model

READER_SYSTEM_PROMPT = """You are a helpful assistant answering a question \
based on your memory of past conversations with this user. You will be \
given your current memory and a question. Answer using ONLY the \
information in the memory. If the memory does not contain enough \
information to answer confidently, say you don't know rather than \
guessing. Be concise and direct."""


def answer_question(memory_content: str, question: str) -> str:
    user_prompt = f"Memory:\n{memory_content}\n\nQuestion: {question}\n\nAnswer:"
    return call_model(READER_SYSTEM_PROMPT, user_prompt, max_tokens=300)


def write_hypotheses_jsonl(results: list[dict], out_path: str) -> None:
    """
    results: list of {"question_id": str, "hypothesis": str}
    Matches the schema required by the official LongMemEval evaluate_qa.py.
    """
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps({"question_id": r["question_id"], "hypothesis": r["hypothesis"]}) + "\n")
