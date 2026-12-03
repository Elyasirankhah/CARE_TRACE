"""Passage records for retrieval. Synthetic text is never given a PMID."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    passage_id: str
    source_id: str
    provenance: str
    kind: str
    text: str
    variable: str

    def __post_init__(self) -> None:
        if self.kind not in {"synthetic", "publication"}:
            raise ValueError("kind must be synthetic or publication")
        if self.kind == "synthetic" and self.source_id.lower().startswith("pmid"):
            raise ValueError("synthetic evidence cannot use a PMID source id")
        if self.kind == "publication" and not self.source_id.lower().startswith("pmid:"):
            raise ValueError("a publication record needs a PMID source id")
        if not self.passage_id or not self.text:
            raise ValueError("passage id and text are required")


def synthetic_passage(
    passage_id: str,
    variable: str,
    text: str,
    corpus_name: str,
) -> Passage:
    return Passage(
        passage_id=passage_id,
        source_id=f"synthetic:{corpus_name}",
        provenance=f"synthetic fixture {corpus_name}",
        kind="synthetic",
        text=text,
        variable=variable,
    )


def publication_passage(
    pmid: str,
    passage_id: str,
    variable: str,
    text: str,
    provenance: str,
) -> Passage:
    """Build a publication passage only when the caller supplies a PMID.

    This function does not look up or invent a paper.
    """
    cleaned = pmid.strip()
    if not cleaned.isdigit():
        raise ValueError("PMID must be the digits of a real PubMed record")
    if not provenance.strip():
        raise ValueError("publication provenance is required")
    return Passage(
        passage_id=passage_id,
        source_id=f"pmid:{cleaned}",
        provenance=provenance,
        kind="publication",
        text=text,
        variable=variable,
    )
