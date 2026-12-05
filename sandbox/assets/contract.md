# Contract recap
```python
# sandbox/__main__.py
def main(prompt_input: str) -> ResultSet   # REQUIRED - gets ONLY the new user turn
def reset() -> None                        # optional - clear conversation/memory between cases
def ingest() -> None                       # optional - build your index once
def warmup() -> None                       # optional - local loading only
```
`ResultSet` (or a dict with the same keys), see `sandbox/__contract__.py`:
| field | meaning |
|---|---|
| `output` | REQUIRED. Full answer text. |
| `final_answer` | Bare value (name, number, date, yes/no, JSON string for extraction). `None` when abstaining. Must appear inside `output`. |
| `abstained` | `True` iff the source of truth cannot answer. `True` on an answerable question scores 0. |
| `citations` | `chunk_id`s from `retrieved` that support the answer, best first. |
| `retrieved` | Ranked chunks `{chunk_id, doc_id, text, score}`; `text` must be verbatim from the named document. |
| `metadata` | Free-form, never scored. |

Rules: stdlib only; no network/tools; never print to stdout (use stderr); you own the
conversation state within a case; exceptions, timeouts and malformed returns count as failures.
Corpus: `<doc_id>.md` files; cases name documents by `doc_id` (file name without extension).
