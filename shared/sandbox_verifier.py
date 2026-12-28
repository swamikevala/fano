"""Network-isolated Bubblewrap (bwrap) Python + SymPy + Balanced-Cube computational verifier.

Modeled on Swami's `verify_sg.py` (W1-W8): translates candidate mathematical insights
into executable symbolic/algebraic falsification & verification scripts and runs them
inside `bwrap --unshare-all` (no network, read-only mounts, tmpfs /tmp, 8s timeout).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.models import Insight, LLMClientInterface
from shared.verification import (
    EvidenceKind,
    EvidenceRecord,
    VerificationOutcome,
    VerificationRecord,
    statement_digest,
    verify_structured_insight,
)

_PY_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_VERIFIED_COUNT_RE = re.compile(r"VERIFIED_CHECKS\s*=\s*(\d+)")
_COUNTEREXAMPLE_RE = re.compile(r"COUNTEREXAMPLE\s*:\s*(\{.*\}|.+)")


def has_nontrivial_assertions(code: str) -> bool:
    """Reject trivial scripts lacking real assertions or containing only `assert True`."""
    lines = [ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert_lines = [ln for ln in lines if ln.startswith("assert ")]
    if not assert_lines:
        return False
    trivial = {"assert true", "assert 1", "assert 1 == 1"}
    return any(ln.lower().rstrip(";") not in trivial for ln in assert_lines)


def execute_in_bwrap_sandbox(script_code: str, timeout_sec: float = 8.0) -> dict[str, Any]:
    """Execute a Python verification script inside network-isolated Bubblewrap (`bwrap --unshare-all`)."""
    bwrap = shutil.which("bwrap")
    repo_root = Path(__file__).resolve().parents[1]
    py_bin = repo_root / ".venv" / "bin" / "python"
    if not py_bin.exists():
        py_bin = Path(shutil.which("python3") or "/usr/bin/python3")

    if not bwrap:
        return {"available": False, "exit_code": -1, "stdout": "", "stderr": "bwrap unavailable"}

    pydeps = repo_root / "data" / "pydeps"
    bc_code = Path("/home/swami/balanced-cube/nov-2026/code")
    py_paths: list[str] = []

    cmd: list[str] = [
        bwrap,
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib",
    ]
    if Path("/lib64").exists():
        cmd.extend(["--ro-bind", "/lib64", "/lib64"])
    if (repo_root / ".venv").exists():
        cmd.extend(["--ro-bind", str(repo_root / ".venv"), str(repo_root / ".venv")])
    if pydeps.is_dir():
        cmd.extend(["--ro-bind", str(pydeps), "/opt/pydeps"])
        py_paths.append("/opt/pydeps")
    if bc_code.is_dir():
        cmd.extend(["--ro-bind", str(bc_code), "/opt/bc_code"])
        py_paths.append("/opt/bc_code")

    cmd.extend([
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--unshare-all",
        "--die-with-parent",
        "--chdir", "/tmp",
        "--setenv", "HOME", "/tmp",
    ])
    if py_paths:
        cmd.extend(["--setenv", "PYTHONPATH", ":".join(py_paths)])
    cmd.extend([str(py_bin), "-c", script_code])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "available": True,
            "exit_code": proc.returncode,
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {"available": True, "exit_code": 124, "stdout": "", "stderr": "Verification timed out"}
    except Exception as exc:
        return {"available": False, "exit_code": -1, "stdout": "", "stderr": str(exc)}


def run_python_script_verification(
    script_code: str,
    *,
    insight_id: str,
    statement_text: str,
) -> VerificationRecord:
    """Run `script_code` in bwrap and produce a cryptographically bound VerificationRecord."""
    now_iso = datetime.now(timezone.utc).isoformat()
    digest = statement_digest(statement_text)
    code_clean = script_code.strip()
    code_hash = hashlib.sha256(code_clean.encode("utf-8")).hexdigest()

    if not has_nontrivial_assertions(code_clean):
        ev = EvidenceRecord(
            kind=EvidenceKind.BOUNDED_SEARCH,
            statement_digest=digest,
            domain="computational_sandbox",
            assumptions=("script lacked nontrivial assertions",),
            dependencies=(),
            source_insight_id=insight_id,
            details={"code_sha256": code_hash},
            limitations="No nontrivial assertions in generated check.",
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.INCONCLUSIVE,
            statement_digest=digest,
            verifier="bwrap_python_sympy_v1",
            evidence=ev,
            witness=None,
            verified_at=now_iso,
        )

    res = execute_in_bwrap_sandbox(code_clean)
    if not res["available"]:
        ev = EvidenceRecord(
            kind=EvidenceKind.REPLAYED_COMPUTATION,
            statement_digest=digest,
            domain="computational_sandbox",
            assumptions=(),
            dependencies=(),
            source_insight_id=insight_id,
            details={"error": res["stderr"]},
            limitations="Bubblewrap sandbox unavailable.",
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.ISOLATION_UNAVAILABLE,
            statement_digest=digest,
            verifier="bwrap_python_sympy_v1",
            evidence=ev,
            witness=None,
            verified_at=now_iso,
        )

    combined_out = res["stdout"] + "\n" + res["stderr"]
    ce_match = _COUNTEREXAMPLE_RE.search(combined_out)
    if ce_match or "AssertionError" in res["stderr"]:
        witness: dict[str, Any] = {
            "exit_code": res["exit_code"],
            "counterexample": ce_match.group(1).strip()[:600] if ce_match else "AssertionError in computational test",
            "stderr_tail": res["stderr"][-500:],
        }
        ev = EvidenceRecord(
            kind=EvidenceKind.COUNTEREXAMPLE_WITNESS,
            statement_digest=digest,
            domain="computational_sandbox",
            assumptions=(),
            dependencies=(),
            source_insight_id=insight_id,
            details={"script": code_clean, "code_sha256": code_hash, "stdout": res["stdout"][-1000:]},
            limitations="Concrete computational counterexample falsified the claim.",
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.COUNTEREXAMPLE,
            statement_digest=digest,
            verifier="bwrap_python_sympy_v1",
            evidence=ev,
            witness=witness,
            verified_at=now_iso,
        )

    vc_match = _VERIFIED_COUNT_RE.search(res["stdout"])
    checks_passed = int(vc_match.group(1)) if vc_match else 0
    if res["exit_code"] == 0 and checks_passed >= 3:
        ev = EvidenceRecord(
            kind=EvidenceKind.REPLAYED_COMPUTATION,
            statement_digest=digest,
            domain="computational_sandbox",
            assumptions=(),
            dependencies=(),
            source_insight_id=insight_id,
            details={
                "script": code_clean,
                "code_sha256": code_hash,
                "checks_passed": checks_passed,
                "exit_code": 0,
                "stdout": res["stdout"][-1000:],
            },
            limitations="Verified via network-isolated Bubblewrap Python + SymPy symbolic/exhaustive execution.",
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.CONFIRMED,
            statement_digest=digest,
            verifier="bwrap_python_sympy_v1",
            evidence=ev,
            witness=None,
            verified_at=now_iso,
        )

    ev = EvidenceRecord(
        kind=EvidenceKind.BOUNDED_SEARCH,
        statement_digest=digest,
        domain="computational_sandbox",
        assumptions=("not computationally conclusive",),
        dependencies=(),
        source_insight_id=insight_id,
        details={
            "code_sha256": code_hash,
            "exit_code": res["exit_code"],
            "checks_passed": checks_passed,
            "stderr": res["stderr"][-600:],
        },
        limitations="Script did not complete >=3 verified checks cleanly.",
        created_at=now_iso,
    )
    return VerificationRecord(
        outcome=VerificationOutcome.INCONCLUSIVE,
        statement_digest=digest,
        verifier="bwrap_python_sympy_v1",
        evidence=ev,
        witness=None,
        verified_at=now_iso,
    )


async def verify_insight_computational(
    insight: Insight,
    llm_client: LLMClientInterface | None = None,
    *,
    allow_llm_codegen: bool = False,
) -> VerificationRecord | None:
    """Verify an insight via structured Fano verifier or network-isolated bwrap Python/SymPy verifier."""
    structured = verify_structured_insight(insight)
    if structured is not None:
        return structured

    # 1. Check if the insight itself includes an embedded ```python verification block
    m = _PY_BLOCK_RE.search(insight.text)
    if m:
        return run_python_script_verification(
            m.group(1),
            insight_id=insight.id,
            statement_text=insight.text,
        )

    # 2. In live CLI daemon mode, synthesize an adversarial SymPy/Python verification script (like verify_sg.py!)
    if not allow_llm_codegen or llm_client is None or os.environ.get("FANO_OFFLINE_TEST") == "1":
        return None

    prompt = (
        "You are an independent mathematical computational verifier (modeled on verify_sg.py).\n"
        "Translate the mathematical claim below into a self-contained Python 3 verification & falsification script "
        "using standard library (`math`, `cmath`, `itertools`, `fractions`) and/or `sympy` (available in sandbox).\n"
        "Rules:\n"
        "1. Try HARD to falsify the claim across edge cases, signs, dimensions, and exhaustive small/symbolic cases.\n"
        "2. If you find ANY counterexample, print `COUNTEREXAMPLE: <details>` and call `raise SystemExit(2)`.\n"
        "3. Include at least 3 distinct, non-trivial `assert` checks verifying exact algebraic/symbolic identities or exhaustive enumerations.\n"
        "4. If the claim is purely philosophical/qualitative with no testable mathematical content, output ONLY `INCONCLUSIVE`.\n"
        "5. At the very end of the script, after all assertions pass, print `VERIFIED_CHECKS=<number_of_assertions>`.\n"
        "6. Output ONLY a single ```python ... ``` code block (or `INCONCLUSIVE`).\n\n"
        f"CLAIM TO TEST:\n{insight.text}\n"
    )
    try:
        backends = llm_client.get_available_backends() if hasattr(llm_client, "get_available_backends") else ["chatgpt"]
        chosen_b = "chatgpt" if "chatgpt" in backends else (backends[0] if backends else "gemini")
        resp = await llm_client.send(chosen_b, prompt, module="explorer")
        m_gen = _PY_BLOCK_RE.search(resp.text or "")
        if not m_gen:
            return None
        return run_python_script_verification(
            m_gen.group(1),
            insight_id=insight.id,
            statement_text=insight.text,
        )
    except Exception:
        return None
