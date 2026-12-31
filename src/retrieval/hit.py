from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    """One retrieved chunk -- structured, not a pre-formatted string.
    eval/harness.py (STEP3) needs to read `page_no` off of this
    mechanically to compute Recall@5/Recall@20/MRR; a formatted
    "page 87: some text..." string would make that fragile to parse
    back apart, and would tie retrieval's output shape to one particular
    way of displaying it (cli.py's, say) instead of letting every
    consumer (CLI, eval harness, future API) format it however it needs.
    """

    cid: str
    text: str
    page_no: int
    score: float
    parent_id: str
    # Set only after reranking (src/retrieval/reranker.py); None otherwise.
    # Kept SEPARATE from `score` (rather than overwriting it) so a reranked
    # Hit still carries its pre-rerank score for comparison/debugging --
    # explain_rerank() below prints both side by side.
    rerank_score: float | None = None
