"""Unit and API tests for the autonomous /triage security workflow."""

from fastapi.testclient import TestClient

from core.triage_agent import format_triage_markdown, run_triage_on_texts
from server.app import app


def test_triage_extracts_and_enriches_code_vulnerabilities():
    sample = """
    DB_PASS = "Sup3rS3cret!2024"
    query = f"SELECT * FROM users WHERE username = '{username}'"
    imported = pickle.loads(data)
    subprocess.run(f"ping -c 1 {host}", shell=True)
    hashlib.md5(password.encode()).hexdigest()
    # Reference advisory CVE-2025-12345 from 192.168.1.50
    """
    res = run_triage_on_texts({"vulnerable-app.py": sample})
    cwes = {f["cwe"] for f in res["findings"]}
    assert "CWE-89" in cwes
    assert "CWE-78" in cwes
    assert "CWE-502" in cwes
    assert "CWE-798" in cwes
    assert "CWE-327" in cwes
    assert "CVE-2025-12345" in res["iocs"]["cves"]
    assert "192.168.1.50" in res["iocs"]["ips"]

    md = format_triage_markdown("Test Client — App Review", res)
    assert "Autonomous Security Triage & Self-Audit" in md
    assert "T1190" in md


def test_triage_guardrail_catches_policy_anti_hallucination_rules():
    policy = (
        "Section 3.5: SMS-based MFA is prohibited.\n"
        "Section 7.1: All applications must follow a documented SDL including threat modeling."
    )
    res = run_triage_on_texts({"large-policy-document.txt": policy})
    guardrail_text = " ".join(res["guardrails"])
    assert "prohibits SMS-based MFA" in guardrail_text
    assert "mandates threat modeling" in guardrail_text


def test_triage_slash_command_endpoint():
    with TestClient(app) as client:
        resp = client.post("/api/command", json={"text": "/new-engagement TriageCo :: Stage3 Test"})
        assert resp.status_code == 200
        triage_resp = client.post("/api/command", json={"text": "/triage"})
        assert triage_resp.status_code == 200
        assert "No documents uploaded" in triage_resp.text
