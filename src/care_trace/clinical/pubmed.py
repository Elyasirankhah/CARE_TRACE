"""Public PubMed abstracts for the clinical feature catalog.

E-utilities returns records that already exist. A PMID is stored only when it
is in the response. Abstracts are the passage text. Full-text PDFs are not fetched.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SEARCHES = (
    ("early_rehabilitation", '("traumatic brain injury"[Title/Abstract]) AND (rehabilitation[Title/Abstract]) AND (early[Title/Abstract]) AND (readmission[Title/Abstract] OR mortality[Title/Abstract] OR death[Title/Abstract])'),
    ("injury_severity", '("traumatic brain injury"[Title/Abstract]) AND (rehabilitation[Title/Abstract]) AND ("Glasgow coma"[Title/Abstract] OR severity[Title/Abstract])'),
    ("comorbidity", '("traumatic brain injury"[Title/Abstract]) AND (rehabilitation[Title/Abstract]) AND (comorbidity[Title/Abstract] OR diabetes[Title/Abstract] OR hypertension[Title/Abstract] OR depression[Title/Abstract])'),
    ("demographics", '("traumatic brain injury"[Title/Abstract]) AND (rehabilitation[Title/Abstract]) AND (age[Title/Abstract]) AND (sex[Title/Abstract] OR race[Title/Abstract] OR ethnicity[Title/Abstract])'),
    ("utilization", '("traumatic brain injury"[Title/Abstract]) AND (readmission[Title/Abstract]) AND (hospitalization[Title/Abstract] OR emergency[Title/Abstract] OR utilization[Title/Abstract])'),
    ("socioeconomic", '("traumatic brain injury"[Title/Abstract]) AND (rehabilitation[Title/Abstract]) AND (income[Title/Abstract] OR education[Title/Abstract] OR insurance[Title/Abstract] OR employment[Title/Abstract])'),
    ("thirty_day", '("traumatic brain injury"[Title/Abstract]) AND ("30-day"[Title/Abstract] OR "thirty day"[Title/Abstract]) AND (readmission[Title/Abstract] OR mortality[Title/Abstract])'),
    ("early_mobilization", '("traumatic brain injury"[Title/Abstract]) AND ("early mobilization"[Title/Abstract] OR "early mobilisation"[Title/Abstract] OR "early rehabilitation"[Title/Abstract])'),
)

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch_literature(retmax: int = 12, pause_s: float = 0.4) -> dict:
    if retmax < 1:
        raise ValueError("retmax must be at least 1")
    found: dict[str, list[str]] = {}
    for topic, term in SEARCHES:
        found[topic] = _esearch(term, retmax)
        time.sleep(pause_s)
    ordered: list[str] = []
    seen: set[str] = set()
    for ids in found.values():
        for pmid in ids:
            if pmid not in seen:
                seen.add(pmid)
                ordered.append(pmid)
    records = []
    for start in range(0, len(ordered), 40):
        batch = ordered[start : start + 40]
        records.extend(_efetch(batch))
        time.sleep(pause_s)
    by_id = {row["pmid"]: row for row in records}
    return {
        "source": "ncbi_eutils_pubmed",
        "retmax_per_query": retmax,
        "queries": [{"topic": topic, "term": term, "pmids": found[topic]} for topic, term in SEARCHES],
        "records": [by_id[pmid] for pmid in ordered if pmid in by_id],
        "n_pmids_requested": len(ordered),
        "n_records_with_text": sum(1 for row in records if row.get("abstract")),
    }


def parse_pubmed_xml(payload: str) -> list[dict]:
    root = ET.fromstring(payload)
    rows = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _text(article.find("./MedlineCitation/PMID"))
        if not pmid.isdigit():
            continue
        title = _text(article.find(".//ArticleTitle"))
        abstract = _abstract(article)
        year = _year(article)
        journal = _text(article.find(".//Journal/Title"))
        rows.append(
            {
                "pmid": pmid,
                "title": title,
                "journal": journal,
                "year": year,
                "abstract": abstract,
                "provenance": f"PubMed PMID {pmid}",
            }
        )
    return rows


def _esearch(term: str, retmax: int) -> list[str]:
    query = urllib.parse.urlencode(
        {
            "db": "pubmed",
            "retmode": "json",
            "retmax": str(retmax),
            "sort": "relevance",
            "term": term,
            "tool": "care-trace",
        }
    )
    payload = json.loads(_get(f"{ESEARCH}?{query}"))
    ids = payload.get("esearchresult", {}).get("idlist", [])
    return [item for item in ids if str(item).isdigit()]


def _efetch(pmids: list[str]) -> list[dict]:
    if not pmids:
        return []
    query = urllib.parse.urlencode(
        {
            "db": "pubmed",
            "retmode": "xml",
            "id": ",".join(pmids),
            "tool": "care-trace",
        }
    )
    return parse_pubmed_xml(_get(f"{EFETCH}?{query}"))


def _get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "CARE-TRACE/clinical"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def _text(node) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def _abstract(article) -> str:
    parts = []
    for node in article.findall(".//Abstract/AbstractText"):
        label = node.attrib.get("Label", "").strip()
        text = "".join(node.itertext()).strip()
        if not text:
            continue
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts)


def _year(article) -> str:
    year = _text(article.find(".//PubDate/Year"))
    if year:
        return year
    medline = _text(article.find(".//PubDate/MedlineDate"))
    return medline[:4] if medline[:4].isdigit() else ""


def write_literature(destination: Path, payload: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload), encoding="utf-8")
