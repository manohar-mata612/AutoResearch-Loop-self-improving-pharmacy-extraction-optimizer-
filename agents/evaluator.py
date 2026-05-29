"""
Evaluator — The Judge
Compares extracted pharmacy data against ground truth, field by field.
Returns an accuracy score (0.0 to 1.0) plus detailed failure analysis.

No LLM involved — this is deterministic Python logic.
"""

import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXTRACTION_FIELDS, FIELD_WEIGHTS


def normalize_string(value):
    """Normalize a string for flexible comparison.
    Lowercases, strips whitespace, removes extra spaces and punctuation."""
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    value = value.lower().strip()
    value = re.sub(r'\s+', ' ', value)
    # Remove trailing periods
    value = value.rstrip('.')
    return value


def normalize_dosage(value):
    """Normalize dosage strings so '20 mg', '20mg', '20 milligram' all match."""
    if value is None:
        return None
    value = str(value).lower().strip()
    # Remove spaces between number and unit
    value = re.sub(r'(\d+)\s*(mg|milligram|milligrams|mcg|microgram|micrograms)', r'\1mg', value)
    # Convert 'milligram' variations to 'mg'
    value = value.replace('milligrams', 'mg').replace('milligram', 'mg')
    value = value.replace('micrograms', 'mcg').replace('microgram', 'mcg')
    return value


def normalize_boolean(value):
    """Normalize boolean-ish values to True/False/None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.lower().strip()
        if lower in ('true', 'yes', '1'):
            return True
        if lower in ('false', 'no', '0'):
            return False
        if lower in ('null', 'none', 'unknown', 'uncertain', 'n/a'):
            return None
    return value


def normalize_quantity(value):
    """Normalize quantity to an integer or None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        # Extract first number from string
        match = re.search(r'\d+', value)
        if match:
            return int(match.group())
    return None


def compare_field(field_name, extracted_value, truth_value):
    """Compare a single field and return (match: bool, detail: str).
    
    Uses field-specific comparison logic:
    - medication, generic_name: normalized string match
    - dosage: normalized dosage match
    - in_stock, generic_available: boolean match
    - quantity: numeric match (with ±10% tolerance)
    - notes: always scores as match (too subjective for exact comparison)
    """
    
    # --- Notes field: always pass (too subjective) ---
    if field_name == "notes":
        # Give partial credit: match if both null, both non-null, or skip
        both_null = (extracted_value is None and truth_value is None)
        both_present = (extracted_value is not None and truth_value is not None)
        if both_null or both_present:
            return True, "notes present" if both_present else "both null"
        return False, f"expected {'non-null' if truth_value else 'null'}, got {'non-null' if extracted_value else 'null'}"
    
    # --- Boolean fields ---
    if field_name in ("in_stock", "generic_available"):
        norm_ext = normalize_boolean(extracted_value)
        norm_truth = normalize_boolean(truth_value)
        if norm_ext == norm_truth:
            return True, f"{norm_ext}"
        return False, f"expected {norm_truth}, got {norm_ext}"
    
    # --- Dosage field ---
    if field_name == "dosage":
        norm_ext = normalize_dosage(extracted_value)
        norm_truth = normalize_dosage(truth_value)
        if norm_ext == norm_truth:
            return True, f"{norm_ext}"
        # Handle None vs None
        if norm_ext is None and norm_truth is None:
            return True, "both null"
        return False, f"expected {norm_truth}, got {norm_ext}"
    
    # --- Quantity field ---
    if field_name == "quantity":
        norm_ext = normalize_quantity(extracted_value)
        norm_truth = normalize_quantity(truth_value)
        # Both None = match
        if norm_ext is None and norm_truth is None:
            return True, "both null"
        # One None = mismatch
        if norm_ext is None or norm_truth is None:
            return False, f"expected {norm_truth}, got {norm_ext}"
        # Numeric match with ±10% tolerance (pharmacists round)
        tolerance = max(1, int(norm_truth * 0.1))
        if abs(norm_ext - norm_truth) <= tolerance:
            return True, f"{norm_ext} (within tolerance of {norm_truth})"
        return False, f"expected {norm_truth}, got {norm_ext}"
    
    # --- String fields (medication, generic_name) ---
    norm_ext = normalize_string(extracted_value)
    norm_truth = normalize_string(truth_value)
    
    # Both None = match
    if norm_ext is None and norm_truth is None:
        return True, "both null"
    # One None = mismatch
    if norm_ext is None or norm_truth is None:
        return False, f"expected {norm_truth}, got {norm_ext}"
    # Exact match after normalization
    if norm_ext == norm_truth:
        return True, f"{norm_ext}"
    # Substring match (e.g., "adderall" in "adderall xr")
    if norm_truth in norm_ext or norm_ext in norm_truth:
        return True, f"partial match: {norm_ext} ~ {norm_truth}"
    return False, f"expected {norm_truth}, got {norm_ext}"


def evaluate_single(extracted, ground_truth):
    """Evaluate a single transcript extraction against its ground truth.
    
    Args:
        extracted: dict — the JSON output from the Runner
        ground_truth: dict — the correct answer
    
    Returns:
        dict with:
          - score: float (0.0 to 1.0)
          - total_weight: float
          - earned_weight: float  
          - field_results: dict of field → {match, detail, weight}
    """
    field_results = {}
    total_weight = 0.0
    earned_weight = 0.0
    
    for field in EXTRACTION_FIELDS:
        weight = FIELD_WEIGHTS.get(field, 1.0)
        total_weight += weight
        
        extracted_value = extracted.get(field)
        truth_value = ground_truth.get(field)
        
        match, detail = compare_field(field, extracted_value, truth_value)
        
        if match:
            earned_weight += weight
        
        field_results[field] = {
            "match": match,
            "detail": detail,
            "weight": weight,
            "extracted": extracted_value,
            "expected": truth_value,
        }
    
    score = earned_weight / total_weight if total_weight > 0 else 0.0
    
    return {
        "score": round(score, 4),
        "total_weight": total_weight,
        "earned_weight": earned_weight,
        "field_results": field_results,
    }


def evaluate_batch(extractions, dataset):
    """Evaluate all extractions against the full dataset.
    
    Args:
        extractions: list of dicts — one extracted JSON per transcript
        dataset: list of dicts — the evaluation dataset entries
    
    Returns:
        dict with:
          - overall_score: float (0.0 to 1.0)
          - per_transcript: list of per-transcript results
          - failure_analysis: list of transcripts scoring below 0.8
          - field_accuracy: dict of field → accuracy across all transcripts
          - run_metadata: dict with aggregated runner stats
          - summary: human-readable summary string
    """
    per_transcript = []
    field_correct_counts = {f: 0 for f in EXTRACTION_FIELDS}
    field_total_counts = {f: 0 for f in EXTRACTION_FIELDS}

    # Aggregate runner metadata
    total_duration_ms = 0
    total_tokens = 0
    total_retries = 0
    parse_errors = 0
    error_transcripts = []
    
    for i, (extraction, entry) in enumerate(zip(extractions, dataset)):
        result = evaluate_single(extraction, entry["ground_truth"])
        result["transcript_id"] = entry["id"]
        result["scenario"] = entry["scenario"]

        # Capture runner metadata if present
        meta = extraction.get("_meta", {})
        result["run_meta"] = meta
        total_duration_ms += meta.get("duration_ms", 0)
        total_tokens += meta.get("tokens_used", 0)
        total_retries += meta.get("retries_used", 0)
        if meta.get("parse_error"):
            parse_errors += 1
            error_transcripts.append(entry["id"])
        if extraction.get("_error"):
            error_transcripts.append(entry["id"])

        per_transcript.append(result)
        
        # Track per-field accuracy
        for field, fr in result["field_results"].items():
            field_total_counts[field] += 1
            if fr["match"]:
                field_correct_counts[field] += 1
    
    # Overall score = average of all transcript scores
    overall_score = sum(r["score"] for r in per_transcript) / len(per_transcript) if per_transcript else 0.0
    
    # Field accuracy across all transcripts
    field_accuracy = {}
    for field in EXTRACTION_FIELDS:
        total = field_total_counts[field]
        correct = field_correct_counts[field]
        field_accuracy[field] = round(correct / total, 4) if total > 0 else 0.0
    
    # Failure analysis — transcripts scoring below 0.8
    failure_analysis = []
    for r in per_transcript:
        if r["score"] < 0.8:
            failed_fields = [
                {
                    "field": fname,
                    "expected": fdata["expected"],
                    "got": fdata["extracted"],
                    "detail": fdata["detail"],
                }
                for fname, fdata in r["field_results"].items()
                if not fdata["match"]
            ]
            failure_analysis.append({
                "transcript_id": r["transcript_id"],
                "scenario": r["scenario"],
                "score": r["score"],
                "failed_fields": failed_fields,
            })
    
    # Sort failures by score (worst first)
    failure_analysis.sort(key=lambda x: x["score"])
    
    # Runner metadata summary
    run_metadata = {
        "total_duration_ms": total_duration_ms,
        "avg_duration_ms": round(total_duration_ms / len(dataset)) if dataset else 0,
        "total_tokens": total_tokens,
        "total_retries": total_retries,
        "parse_errors": parse_errors,
        "error_transcripts": error_transcripts,
    }

    # Summary
    summary = (
        f"Overall Score: {overall_score:.4f} | "
        f"Transcripts: {len(per_transcript)} | "
        f"Passing (≥0.8): {sum(1 for r in per_transcript if r['score'] >= 0.8)} | "
        f"Failing (<0.8): {len(failure_analysis)}"
    )
    
    return {
        "overall_score": round(overall_score, 4),
        "per_transcript": per_transcript,
        "failure_analysis": failure_analysis,
        "field_accuracy": field_accuracy,
        "run_metadata": run_metadata,
        "summary": summary,
    }


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Evaluator Self-Test")
    print("=" * 60)
    
    # Test 1: Perfect extraction
    print("\n--- Test 1: Perfect match ---")
    extracted = {
        "medication": "Adderall",
        "dosage": "20mg",
        "in_stock": True,
        "generic_available": False,
        "generic_name": None,
        "quantity": 45,
        "notes": None,
    }
    truth = {
        "medication": "Adderall",
        "dosage": "20mg",
        "in_stock": True,
        "generic_available": False,
        "generic_name": None,
        "quantity": 45,
        "notes": None,
    }
    result = evaluate_single(extracted, truth)
    print(f"  Score: {result['score']} (expected 1.0)")
    assert result["score"] == 1.0, f"Expected 1.0, got {result['score']}"
    print("  ✅ Passed")
    
    # Test 2: Partially wrong extraction
    print("\n--- Test 2: Partial match ---")
    extracted2 = {
        "medication": "Adderall",
        "dosage": "20mg",
        "in_stock": False,         # WRONG
        "generic_available": False,
        "generic_name": None,
        "quantity": 45,
        "notes": None,
    }
    result2 = evaluate_single(extracted2, truth)
    print(f"  Score: {result2['score']} (should be < 1.0)")
    assert result2["score"] < 1.0, "Should be less than 1.0"
    print(f"  in_stock matched: {result2['field_results']['in_stock']['match']}")
    assert not result2["field_results"]["in_stock"]["match"], "in_stock should not match"
    print("  ✅ Passed")
    
    # Test 3: Dosage normalization
    print("\n--- Test 3: Dosage normalization ---")
    extracted3 = {
        "medication": "Adderall",
        "dosage": "20 milligram",  # Different format
        "in_stock": True,
        "generic_available": False,
        "generic_name": None,
        "quantity": 45,
        "notes": None,
    }
    result3 = evaluate_single(extracted3, truth)
    print(f"  Score: {result3['score']} (should be 1.0 — dosage normalized)")
    assert result3["score"] == 1.0, f"Expected 1.0 after normalization, got {result3['score']}"
    print("  ✅ Passed")
    
    # Test 4: Quantity tolerance
    print("\n--- Test 4: Quantity within tolerance ---")
    extracted4 = {
        "medication": "Adderall",
        "dosage": "20mg",
        "in_stock": True,
        "generic_available": False,
        "generic_name": None,
        "quantity": 43,  # Within 10% of 45
        "notes": None,
    }
    result4 = evaluate_single(extracted4, truth)
    print(f"  Score: {result4['score']} (should be 1.0 — quantity within tolerance)")
    assert result4["score"] == 1.0, f"Expected 1.0, got {result4['score']}"
    print("  ✅ Passed")
    
    # Test 5: Boolean normalization
    print("\n--- Test 5: Boolean normalization ---")
    extracted5 = {
        "medication": "Adderall",
        "dosage": "20mg",
        "in_stock": "true",  # String instead of bool
        "generic_available": "false",
        "generic_name": None,
        "quantity": 45,
        "notes": None,
    }
    result5 = evaluate_single(extracted5, truth)
    print(f"  Score: {result5['score']} (should be 1.0 — booleans normalized)")
    assert result5["score"] == 1.0, f"Expected 1.0, got {result5['score']}"
    print("  ✅ Passed")
    
    # Test 6: Batch evaluation
    print("\n--- Test 6: Batch evaluation ---")
    dataset = [
        {"id": "t1", "scenario": "test1", "ground_truth": truth},
        {"id": "t2", "scenario": "test2", "ground_truth": truth},
    ]
    extractions = [extracted, extracted2]  # One perfect, one partial
    batch_result = evaluate_batch(extractions, dataset)
    print(f"  Overall score: {batch_result['overall_score']}")
    print(f"  Summary: {batch_result['summary']}")
    print(f"  Failures: {len(batch_result['failure_analysis'])}")
    print(f"  Field accuracy: {batch_result['field_accuracy']}")
    assert 0 < batch_result["overall_score"] < 1.0, "Should be between 0 and 1"
    print("  ✅ Passed")
    
    # Test 7: Null handling
    print("\n--- Test 7: Null vs null ---")
    extracted_null = {
        "medication": "Ozempic",
        "dosage": "1mg",
        "in_stock": False,
        "generic_available": False,
        "generic_name": None,
        "quantity": None,
        "notes": "Out of stock",
    }
    truth_null = {
        "medication": "Ozempic",
        "dosage": "1mg",
        "in_stock": False,
        "generic_available": False,
        "generic_name": None,
        "quantity": None,
        "notes": "Out of stock for two weeks.",
    }
    result7 = evaluate_single(extracted_null, truth_null)
    print(f"  Score: {result7['score']} (should be 1.0 — nulls match)")
    assert result7["score"] == 1.0, f"Expected 1.0, got {result7['score']}"
    print("  ✅ Passed")
    
    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)