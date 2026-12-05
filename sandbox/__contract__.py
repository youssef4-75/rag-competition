"""Types returned by main(). A plain dict with the same keys is also accepted."""
from dataclasses import dataclass, field


@dataclass
class Retrieved:
    chunk_id: str
    doc_id: str
    text: str          # verbatim from the named corpus document
    score: float = 0.0


@dataclass
class ResultSet:
    output: str                          # REQUIRED: full answer shown to the user
    final_answer: "str | None" = None    # bare value; None/"" when abstaining
    abstained: "bool | None" = None      # True iff the source of truth cannot answer
    citations: "list[str]" = field(default_factory=list)   # chunk_ids, best first
    retrieved: "list[Retrieved]" = field(default_factory=list)  # ranked, best first
    metadata: dict = field(default_factory=dict)           # never scored
