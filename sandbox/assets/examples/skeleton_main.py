"""Skeleton: copy to sandbox/__main__.py and fill in the TODOs. Stdlib only."""
import sys
from pathlib import Path

CORPUS = Path(__file__).resolve().parent.parent.parent / "corpus"   # repo corpus; same docs as assets/source_of_truth
chunks, history = [], []


def ingest():
    # TODO: for each *.md in CORPUS, split into chunks {"chunk_id","doc_id","text"} and append to `chunks`
    pass


def reset():
    history.clear()


def main(prompt_input: str):
    history.append(prompt_input)
    # TODO: retrieve -> read -> answer with citations, or abstain
    print("debug goes to stderr", file=sys.stderr)
    return {"output": "I cannot answer that from the source of truth.",
            "final_answer": None, "abstained": True, "citations": [], "retrieved": []}
