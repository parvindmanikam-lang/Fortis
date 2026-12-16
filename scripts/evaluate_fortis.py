"""Offline evaluation metric script for Fortis's /triage pipeline.

Computes micro/macro CWE Precision, Recall, and F1-score, plus CVE extraction
recall and policy guardrail hit rate on an offline benchmark dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.triage_agent import run_triage_on_texts  # noqa: E402


def evaluate_dataset(dataset_path: Path) -> Dict[str, object]:
    cases = json.loads(dataset_path.read_text(encoding="utf-8-sig"))

    tp = fp = fn = 0
    per_case_f1: List[float] = []
    cve_expected_total = 0
    cve_matched_total = 0
    guardrail_expected_total = 0
    guardrail_matched_total = 0

    for case in cases:
        res = run_triage_on_texts({case["filename"]: case["content"]})
        pred_cwes: Set[str] = {f["cwe"] for f in res["findings"]}  # type: ignore[index]
        gold_cwes: Set[str] = set(case.get("expected_cwes", []))

        case_tp = len(pred_cwes & gold_cwes)
        case_fp = len(pred_cwes - gold_cwes)
        case_fn = len(gold_cwes - pred_cwes)

        tp += case_tp
        fp += case_fp
        fn += case_fn

        if case_tp == 0 and case_fp == 0 and case_fn == 0:
            per_case_f1.append(1.0)
        else:
            denom = 2 * case_tp + case_fp + case_fn
            per_case_f1.append((2 * case_tp) / denom if denom else 0.0)

        gold_cves: Set[str] = {c.upper() for c in case.get("expected_cves", [])}
        pred_cves: Set[str] = {c.upper() for c in res["iocs"]["cves"]}  # type: ignore[index]
        cve_expected_total += len(gold_cves)
        cve_matched_total += len(gold_cves & pred_cves)

        gold_gr = int(case.get("expected_guardrails", 0))
        pred_gr = len(res["guardrails"])  # type: ignore[arg-type]
        guardrail_expected_total += gold_gr
        guardrail_matched_total += min(pred_gr, gold_gr)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    micro_f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    macro_f1 = sum(per_case_f1) / len(per_case_f1) if per_case_f1 else 0.0

    cve_recall = (
        cve_matched_total / cve_expected_total if cve_expected_total else 1.0
    )
    guardrail_rate = (
        guardrail_matched_total / guardrail_expected_total
        if guardrail_expected_total
        else 1.0
    )

    return {
        "cases_evaluated": len(cases),
        "cwe_tp": tp,
        "cwe_fp": fp,
        "cwe_fn": fn,
        "cwe_precision": round(precision, 4),
        "cwe_recall": round(recall, 4),
        "cwe_micro_f1": round(micro_f1, 4),
        "cwe_macro_f1": round(macro_f1, 4),
        "cve_extraction_recall": round(cve_recall, 4),
        "guardrail_hit_rate": round(guardrail_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Fortis triage metrics offline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "eval_dataset.json",
        help="Path to evaluation JSON dataset",
    )
    args = parser.parse_args()
    metrics = evaluate_dataset(args.dataset)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
