"""
Deterministic framework control validator.

Loads Fortis's local framework JSON catalogs (NIST CSF, OWASP Top 10,
CIS Controls, CIS Benchmarks) and verifies that LLM-generated framework
mappings reference real control IDs before report validation and PDF export.
Hallucinated or unverified control IDs are deterministically stripped to None.
"""
import json
import logging
import os
import re
from functools import lru_cache
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_CATALOG_FILES = {
    "NIST_CSF": "nist_csf.json",
    "OWASP_TOP10": "owasp_top10.json",
    "CIS_CONTROLS": "cis_controls.json",
    "CIS_BENCHMARKS": "cis_benchmarks.json",
}

_FRAMEWORK_ALIASES = {
    "nist_csf": "NIST_CSF",
    "nist csf": "NIST_CSF",
    "nist csf 2.0": "NIST_CSF",
    "nist": "NIST_CSF",
    "owasp_top10": "OWASP_TOP10",
    "owasp top 10": "OWASP_TOP10",
    "owasp": "OWASP_TOP10",
    "cis_controls": "CIS_CONTROLS",
    "cis controls": "CIS_CONTROLS",
    "cis": "CIS_CONTROLS",
    "cis_benchmarks": "CIS_BENCHMARKS",
    "cis benchmarks": "CIS_BENCHMARKS",
}


def _normalize_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value.strip().upper())


@lru_cache(maxsize=1)
def load_control_catalog() -> Dict[str, Dict[str, str]]:
    """Return {FRAMEWORK: {normalized_id: canonical_id}} from local JSON catalogs."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    catalog: Dict[str, Dict[str, str]] = {}

    for fw_name, filename in _CATALOG_FILES.items():
        path = os.path.join(base_dir, filename)
        controls: Dict[str, str] = {}
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    items = json.load(fh)
                if isinstance(items, list):
                    for entry in items:
                        if isinstance(entry, dict):
                            cid = str(entry.get("id") or entry.get("control_id") or "").strip()
                            if cid:
                                controls[_normalize_key(cid)] = cid
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not load framework catalog %s: %s", filename, exc)
        catalog[fw_name] = controls

    return catalog


def validate_control(
    framework: Optional[str],
    control_id: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Validate and canonicalize a (framework, control_id) pair against local catalogs.

    Returns (canonical_framework, canonical_control_id) if valid, else (None, None).
    """
    if not framework or not control_id:
        return None, None

    fw_raw = str(framework).strip()
    cid_raw = str(control_id).strip()
    if not fw_raw or not cid_raw:
        return None, None

    canonical_fw = _FRAMEWORK_ALIASES.get(fw_raw.lower())
    if not canonical_fw:
        logger.warning("Rejected unverified framework '%s' (control '%s')", fw_raw, cid_raw)
        return None, None

    catalog = load_control_catalog()
    fw_controls = catalog.get(canonical_fw, {})

    # Strip accidental framework prefix inside control_id (e.g., "NIST CSF PR.AA" -> "PR.AA")
    cid_clean = re.sub(
        r"^(?:NIST[\s_]*CSF|OWASP[\s_]*TOP[\s_]*10|CIS[\s_]*(?:CONTROLS|BENCHMARKS)?)\s*[:\-]?\s*",
        "",
        cid_raw,
        flags=re.IGNORECASE,
    ).strip()

    canonical_cid = fw_controls.get(_normalize_key(cid_clean))
    if canonical_cid:
        return canonical_fw, canonical_cid

    logger.warning(
        "Stripped hallucinated control ID '%s' for framework '%s'",
        cid_raw,
        canonical_fw,
    )
    return None, None