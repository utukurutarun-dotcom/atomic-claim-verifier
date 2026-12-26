"""Atomic Claim Verifier V5 backend.

Preserves the notebook's V5 evidence-eligibility, reviewed-conflict,
retrieval-match, citation-page, unit/currency, and exact-value checks.
The FAISS/BM25/RRF score is used for ranking only, never as confidence.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
EVIDENCE_PATH = BASE_DIR / "evidence.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_evidence(path: Path = EVIDENCE_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("evidence.json must contain a JSON list")
    required = {
        "metric", "year", "value", "currency", "unit", "source_document",
        "source_page", "source_table", "validation_status", "verification_level"
    }
    for i, record in enumerate(records):
        missing = required - set(record)
        if missing:
            raise ValueError(f"Evidence record {i} is missing: {sorted(missing)}")
    return records


structured_income_evidence = load_evidence()
financial_retrieval_records = structured_income_evidence

metric_aliases = {
    "Revenue": ["revenue"],
    "Cost of revenue": ["cost of revenue"],
    "Gross profit": ["gross profit"],
    "Selling, general and administrative expenses": [
        "selling, general and administrative expenses", "sga expenses"
    ],
    "Operating income (loss)": ["operating income (loss)", "operating income", "operating loss"],
    "Interest income (expense), net": [
        "interest income (expense), net", "interest income expense net", "net interest income"
    ],
    "Interest income on note receivable": ["interest income on note receivable"],
    "Foreign exchange loss": ["foreign exchange loss"],
    "Total other income": ["total other income"],
    "Net income (loss) before income taxes": [
        "net income (loss) before income taxes", "income before income taxes", "pretax income"
    ],
    "Income tax (expense) benefit": [
        "income tax (expense) benefit", "income tax expense benefit", "income tax expense", "income tax benefit"
    ],
    "Net income (loss)": ["net income (loss)", "net income", "net loss"],
    "Net income (loss) attributable to common stockholders": [
        "net income (loss) attributable to common stockholders",
        "net income attributable to common stockholders"
    ],
    "Foreign currency translation gain (loss)": [
        "foreign currency translation gain (loss)", "foreign currency translation"
    ],
    "Comprehensive income (loss)": [
        "comprehensive income (loss)", "comprehensive income", "comprehensive loss"
    ],
}


def recognize_financial_metric(claim_text: str):
    text_lower = claim_text.lower()
    aliases = [(alias, metric) for metric, values in metric_aliases.items() for alias in values]
    aliases.sort(key=lambda item: len(item[0]), reverse=True)
    for alias, metric in aliases:
        if alias in text_lower:
            return metric
    return None


def parse_financial_numbers(claim_text: str, exclude_year: bool = True):
    pattern = (
        r"(?<![\w])(?:"
        r"\(\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)"
        r"|-?\s*\$?\s*\d[\d,]*(?:\.\d+)?"
        r")(?![\w])"
    )
    matches = re.findall(pattern, claim_text)
    year_match = re.search(r"\b(20\d{2})\b", claim_text)
    year = int(year_match.group(1)) if year_match and exclude_year else None
    parsed = []
    for raw in matches:
        cleaned = raw.replace("$", "").replace(",", "").strip()
        if cleaned.startswith("(") and cleaned.endswith(")"):
            value = -float(cleaned[1:-1].strip())
        else:
            value = float(cleaned)
        if year is not None and value == year:
            continue
        parsed.append({"original": raw, "value": value})
    return parsed


# Lazy model/index creation avoids downloading the model until the first verification.
_model = None
_faiss_index = None
_bm25 = None
_financial_documents: list[str] = []


def _tokenize(text: str):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _ensure_retrieval_index():
    global _model, _faiss_index, _bm25, _financial_documents
    if _faiss_index is not None:
        return
    _model = SentenceTransformer(MODEL_NAME)
    _financial_documents = [
        (
            f"Financial metric: {r['metric']}. Reporting year: {r['year']}. "
            f"Value: {r['value']} {r['currency']} {r['unit']}. "
            f"Source: {r['source_document']}. Page: {r['source_page']}. "
            f"Table: {r['source_table']}."
        )
        for r in financial_retrieval_records
    ]
    vectors = _model.encode(
        _financial_documents, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    _faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    _faiss_index.add(vectors)
    _bm25 = BM25Okapi([_tokenize(doc) for doc in _financial_documents])


def hybrid_retrieve_financial_v2(query: str, top_k: int = 5, candidate_k: int = 15, rrf_k: int = 60):
    _ensure_retrieval_index()
    query_vector = _model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    _, semantic_indices = _faiss_index.search(
        query_vector, min(candidate_k, len(_financial_documents))
    )
    semantic_ranks = {
        int(idx): rank for rank, idx in enumerate(semantic_indices[0], start=1) if idx >= 0
    }
    bm25_scores = _bm25.get_scores(_tokenize(query))
    keyword_indices = np.argsort(bm25_scores)[::-1][:candidate_k]
    keyword_ranks = {int(idx): rank for rank, idx in enumerate(keyword_indices, start=1)}
    combined_scores = {}
    for idx in set(semantic_ranks) | set(keyword_ranks):
        score = 0.0
        if idx in semantic_ranks:
            score += 1 / (rrf_k + semantic_ranks[idx])
        if idx in keyword_ranks:
            score += 1 / (rrf_k + keyword_ranks[idx])
        combined_scores[idx] = score
    ranked_indices = sorted(combined_scores, key=combined_scores.get, reverse=True)[:top_k]
    results = []
    for idx in ranked_indices:
        record = financial_retrieval_records[idx]
        results.append({
            key: record.get(key) for key in (
                "metric", "year", "value", "currency", "unit", "source_document",
                "source_page", "source_table", "validation_status", "verification_level",
                "arithmetic_consistency", "extraction_method"
            )
        } | {
            "semantic_rank": semantic_ranks.get(idx),
            "keyword_rank": keyword_ranks.get(idx),
            "rrf_score": combined_scores[idx],
        })
    return results


def verify_financial_claim_v2(claim_text: str, citation_page=None):
    metric = recognize_financial_metric(claim_text)
    if metric is None:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Financial metric not recognized"}
    year_match = re.search(r"\b(20\d{2})\b", claim_text)
    if not year_match:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Reporting year missing"}
    year = int(year_match.group(1))
    numbers = parse_financial_numbers(claim_text)
    if len(numbers) != 1:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Exactly one financial value is required"}
    claimed_value = numbers[0]["value"]
    text_lower = claim_text.lower()
    if "thousand" not in text_lower:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "USD thousands unit is required"}
    if "usd" not in text_lower and "$" not in claim_text:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "USD currency is required"}
    matches = [r for r in structured_income_evidence if r["metric"] == metric and r["year"] == year]
    if not matches:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Matching evidence not found"}
    record = matches[0]

    # Citation page is taken from the matched stored evidence record.
    # If a caller explicitly supplies a page, retain the legacy mismatch check.
    if citation_page is not None and record["source_page"] != citation_page:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Citation page mismatch"}
    if record["validation_status"] != "SOURCE_OCR_MATCH_REVIEWED":
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Source evidence is not reviewed"}
    if record["currency"] != "USD":
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Currency mismatch"}
    if record["unit"] != "USD thousands":
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Unit mismatch"}
    if claimed_value != float(record["value"]):
        return {
            "status": "INSUFFICIENT_EVIDENCE", "reason": "Financial value mismatch",
            "claimed_value": claimed_value, "source_value": record["value"]
        }
    return {
        "status": "SUPPORTED", "reason": "Claim matches reviewed financial evidence",
        "metric": metric, "year": year, "value": record["value"],
        "currency": record["currency"], "unit": record["unit"],
        "source_page": record["source_page"], "source_table": record["source_table"],
        "verification_level": record["verification_level"],
        "citation_validation": "AUTOMATIC_FROM_STORED_EVIDENCE"
    }


def verify_financial_claim_hybrid_v3(claim_text: str, citation_page=None):
    metric = recognize_financial_metric(claim_text)
    year_match = re.search(r"\b(20\d{2})\b", claim_text)
    year = int(year_match.group(1)) if year_match else None
    retrieved = hybrid_retrieve_financial_v2(claim_text, top_k=10, candidate_k=15)
    source_record = next((r for r in financial_retrieval_records if r.get("metric") == metric and r.get("year") == year), None)
    if source_record is None:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Original evidence record not found", "retrieval_match": False}
    retrieved_record = next((r for r in retrieved if r.get("metric") == metric and r.get("year") == year), None)
    if retrieved_record is None:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Matching evidence not retrieved", "retrieval_match": False}
    exact_fields = ["value", "currency", "unit", "source_document", "source_page", "source_table", "validation_status", "verification_level"]
    exact_match = all(retrieved_record.get(field) == source_record.get(field) for field in exact_fields)
    if not exact_match:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Retrieved evidence does not match original source record", "metric": metric, "year": year, "retrieval_match": False}
    verification = verify_financial_claim_v2(claim_text, citation_page=citation_page)
    if verification.get("status") == "SUPPORTED":
        verifier_match = (
            verification.get("metric") == metric and verification.get("year") == year
            and verification.get("value") == source_record.get("value")
            and verification.get("source_page") == source_record.get("source_page")
            and source_record.get("validation_status") == "SOURCE_OCR_MATCH_REVIEWED"
        )
        if not verifier_match:
            verification["status"] = "INSUFFICIENT_EVIDENCE"
            verification["reason"] = "Verifier evidence consistency check failed"
    verification["retrieval_method"] = "FAISS + BM25 + RRF"
    verification["retrieval_match"] = True
    verification["exact_record_match"] = True
    verification["retrieved_count"] = len(retrieved)
    return verification


def find_reviewed_conflicts(records, metric=None, year=None):
    groups = defaultdict(list)
    for record in records:
        if record.get("validation_status") != "SOURCE_OCR_MATCH_REVIEWED":
            continue
        if metric is not None and record.get("metric") != metric:
            continue
        if year is not None and record.get("year") != year:
            continue
        groups[(record.get("metric"), record.get("year"))].append(record)
    conflicts = []
    for key, group in groups.items():
        values = set(record.get("value") for record in group)
        if len(values) > 1:
            conflicts.append({
                "metric": key[0], "year": key[1], "values": sorted(values),
                "record_count": len(group), "source_pages": [r.get("source_page") for r in group]
            })
    return conflicts


def verify_financial_claim_hybrid_v4(claim_text: str, citation_page=None, evidence_records=None):
    if evidence_records is None:
        evidence_records = structured_income_evidence
    metric = recognize_financial_metric(claim_text)
    year_match = re.search(r"\b(20\d{2})\b", claim_text)
    year = int(year_match.group(1)) if year_match else None
    conflicts = find_reviewed_conflicts(evidence_records, metric=metric, year=year)
    if conflicts:
        return {
            "status": "CONFLICTING_EVIDENCE",
            "reason": "Multiple reviewed records contain different values",
            "metric": metric, "year": year, "conflicts": conflicts
        }
    return verify_financial_claim_hybrid_v3(claim_text, citation_page=citation_page)


def check_evidence_eligibility(metric: str, year: int):
    matching_records = [r for r in structured_income_evidence if r.get("metric") == metric and r.get("year") == year]
    if not matching_records:
        return {"eligible": False, "reason": "Evidence record not found"}
    reviewed_records = [
        r for r in matching_records
        if r.get("validation_status") == "SOURCE_OCR_MATCH_REVIEWED"
        and r.get("verification_level") == "OCR_TEXT_REVIEWED"
    ]
    if not reviewed_records:
        return {"eligible": False, "reason": "No source-reviewed evidence"}
    values = set(r.get("value") for r in reviewed_records)
    if len(values) > 1:
        return {"eligible": False, "reason": "Conflicting reviewed evidence"}
    return {
        "eligible": True, "reason": "Source-reviewed evidence available",
        "record_count": len(reviewed_records), "value": reviewed_records[0].get("value"),
        "source_page": reviewed_records[0].get("source_page")
    }


def verify_financial_claim_hybrid_v5(claim_text: str, citation_page=None):
    metric = recognize_financial_metric(claim_text)
    year_match = re.search(r"\b(20\d{2})\b", claim_text)
    year = int(year_match.group(1)) if year_match else None
    if not metric or not year:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "Metric or year not identified"}
    eligibility = check_evidence_eligibility(metric, year)
    if not eligibility["eligible"]:
        return {
            "status": "INSUFFICIENT_EVIDENCE", "reason": eligibility["reason"],
            "metric": metric, "year": year, "eligibility_check": False
        }
    result = verify_financial_claim_hybrid_v4(claim_text, citation_page=citation_page)
    result["eligibility_check"] = True
    return result


def evidence_summary():
    reviewed = sum(
        r.get("validation_status") == "SOURCE_OCR_MATCH_REVIEWED"
        and r.get("verification_level") == "OCR_TEXT_REVIEWED"
        for r in structured_income_evidence
    )
    return {"total_records": len(structured_income_evidence), "reviewed_records": reviewed,
            "unreviewed_records": len(structured_income_evidence) - reviewed}

