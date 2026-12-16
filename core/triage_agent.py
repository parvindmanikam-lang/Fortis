"""Autonomous offline security triage, IOC enrichment, and self-audit workflow.

Provides a deterministic 3-stage pipeline invoked via the `/triage` slash command:
  1. Artifact & IOC extraction across all ingested engagement chunks.
  2. Offline threat-intelligence enrichment (CWE + MITRE ATT&CK mapping).
  3. Policy guardrail self-audit to prevent security-degrading LLM hallucinations.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Tuple

from core.vectorstore import get_document_chunks, list_engagement_files


@dataclass(frozen=True)
class TriageRule:
    rule_id: str
    title: str
    severity: str
    cwe: str
    attack: str
    pattern: re.Pattern


# Stage 1 & 2: Deterministic detection + offline CWE / MITRE ATT&CK enrichment rules
TRIAGE_RULES: List[TriageRule] = [
    TriageRule(
        "TRG-01",
        "SQL Injection (String Interpolation)",
        "Critical",
        "CWE-89",
        "T1190 (Exploit Public-Facing Application)",
        re.compile(r"(SELECT|INSERT|UPDATE|DELETE)\s+.{0,80}\{[^}]+\}", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-02",
        "OS Command Injection (shell=True)",
        "Critical",
        "CWE-78",
        "T1059 (Command and Scripting Interpreter)",
        re.compile(r"subprocess\.\w+\([^)]*shell\s*=\s*True", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-03",
        "Insecure Deserialization (pickle)",
        "Critical",
        "CWE-502",
        "T1059.006 (Python Execution)",
        re.compile(r"pickle\.loads?\(", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-04",
        "Hardcoded Credentials / API Keys",
        "Critical",
        "CWE-798",
        "T1552.001 (Credentials in Files)",
        re.compile(
            r"(DB_PASS|API_KEY|SECRET_KEY|password\s*0|enable\s+secret|community\s+public)\s*[:=]?",
            re.IGNORECASE,
        ),
    ),
    TriageRule(
        "TRG-05",
        "Unrestricted Cloud IAM Wildcard / MFA Denial",
        "Critical",
        "CWE-284",
        "T1078.004 (Cloud Accounts)",
        re.compile(r'("Action"\s*:\s*"\*"|"Principal"\s*:\s*"\*"|DenyMFASetup)', re.IGNORECASE),
    ),
    TriageRule(
        "TRG-06",
        "Server-Side Request Forgery (Unvalidated URL Fetch)",
        "High",
        "CWE-918",
        "T1090 (Proxy / Internal Pivoting)",
        re.compile(r"requests\.(get|post)\(\s*url\b", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-07",
        "Path Traversal Risk (Unsanitized File Join)",
        "High",
        "CWE-22",
        "T1083 (File and Directory Discovery)",
        re.compile(r"os\.path\.join\([^)]*filename", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-08",
        "Production Debug Mode Enabled",
        "High",
        "CWE-489",
        "T1190 (Exploit Public-Facing Application)",
        re.compile(r"debug\s*=\s*True", re.IGNORECASE),
    ),
    TriageRule(
        "TRG-09",
        "Weak Cryptography / Cleartext Management Protocol",
        "High",
        "CWE-327",
        "T1040 (Network Sniffing)",
        re.compile(
            r"\b(hashlib\.md5|encryption\s+des|hash\s+md5|ssh\s+version\s+1|transport\s+input\s+telnet|ip\s+http\s+server)\b",
            re.IGNORECASE,
        ),
    ),
]

CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)

# Stage 3: Guardrails preventing security-degrading LLM recommendations
POLICY_GUARDRAILS: List[Tuple[re.Pattern, str]] = [
    (
        re.compile(r"sms.{0,25}prohibited|prohibit.{0,25}sms", re.IGNORECASE),
        "Policy explicitly **prohibits SMS-based MFA** (good security practice). Do NOT recommend re-enabling SMS MFA.",
    ),
    (
        re.compile(r"sdl.{0,40}threat\s+modeling|threat\s+modeling", re.IGNORECASE),
        "Policy explicitly **mandates threat modeling** in the SDL. Verify evidence before flagging it as missing.",
    ),
]


def run_triage_on_texts(file_texts: Dict[str, str]) -> Dict[str, object]:
    """Execute the 3-stage offline triage workflow over {filename: full_text}."""
    findings: List[Dict[str, str]] = []
    seen_keys = set()
    cves, ips, urls = set(), set(), set()
    guardrails: List[str] = []

    for filename, text in file_texts.items():
        for rule in TRIAGE_RULES:
            match = rule.pattern.search(text)
            if match:
                key = (filename, rule.rule_id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    snippet = match.group(0).strip().replace("\n", " ")[:70]
                    findings.append(
                        {
                            "rule_id": rule.rule_id,
                            "file": filename,
                            "title": rule.title,
                            "severity": rule.severity,
                            "cwe": rule.cwe,
                            "attack": rule.attack,
                            "evidence": snippet,
                        }
                    )

        cves.update(m.upper() for m in CVE_RE.findall(text))
        ips.update(IPV4_RE.findall(text))
        urls.update(URL_RE.findall(text))

        for pattern, note in POLICY_GUARDRAILS:
            if pattern.search(text) and note not in guardrails:
                guardrails.append(note)

    sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), f["rule_id"]))

    return {
        "files_scanned": list(file_texts.keys()),
        "findings": findings,
        "iocs": {
            "cves": sorted(cves),
            "ips": sorted(ips),
            "urls": sorted(urls),
        },
        "guardrails": guardrails,
    }


def format_triage_markdown(engagement_label: str, result: Dict[str, object]) -> str:
    """Render triage results as a consultant-ready Markdown summary for Fortis chat."""
    findings: List[Dict[str, str]] = result["findings"]  # type: ignore[assignment]
    iocs: Dict[str, List[str]] = result["iocs"]  # type: ignore[assignment]
    guardrails: List[str] = result["guardrails"]  # type: ignore[assignment]
    files: List[str] = result["files_scanned"]  # type: ignore[assignment]

    crit = sum(1 for f in findings if f["severity"] == "Critical")
    high = sum(1 for f in findings if f["severity"] == "High")

    lines = [
        f"### Autonomous Security Triage & Self-Audit — {engagement_label}",
        f"**Files Scanned:** {len(files)} (`{', '.join(files)}`) | "
        f"**Verified Signals:** {len(findings)} ({crit} Critical, {high} High)",
        "",
    ]

    if findings:
        lines.append("| ID | Severity | Finding | CWE | MITRE ATT&CK | Evidence |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for f in findings:
            lines.append(
                f"| `{f['rule_id']}` | **{f['severity']}** | {f['title']} | "
                f"`{f['cwe']}` | {f['attack']} | `{f['evidence']}` |"
            )
    else:
        lines.append("_No high-confidence static signature matches found; proceed with LLM policy review._")

    lines.append("")
    lines.append("**Extracted IOCs & External Identifiers (Offline):**")
    lines.append(f"- **CVEs:** {', '.join(iocs['cves']) if iocs['cves'] else 'None detected'}")
    lines.append(f"- **IPv4 Addresses:** {', '.join(iocs['ips'][:10]) if iocs['ips'] else 'None detected'}")
    lines.append(f"- **URLs:** {', '.join(iocs['urls'][:5]) if iocs['urls'] else 'None detected'}")

    if guardrails:
        lines.append("")
        lines.append("**Self-Audit Anti-Hallucination Guardrails:**")
        for g in guardrails:
            lines.append(f"- {g}")

    return "\n".join(lines)


def run_engagement_triage(engagement_id: str, engagement_label: str) -> str:
    """Load all ingested chunks for an engagement and return the Markdown triage report."""
    files = list_engagement_files(engagement_id)
    if not files:
        return "No documents uploaded in the active engagement yet. Attach a file first, then run `/triage`."

    file_texts: Dict[str, str] = {}
    for fname in files:
        chunks = get_document_chunks(engagement_id, fname)
        file_texts[fname] = "\n".join(chunks)

    result = run_triage_on_texts(file_texts)
    return format_triage_markdown(engagement_label, result)
