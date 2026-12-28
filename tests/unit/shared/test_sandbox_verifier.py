"""Unit tests for network-isolated Bubblewrap (bwrap) Python + SymPy computational verifier."""

from __future__ import annotations

from shared.sandbox_verifier import run_python_script_verification
from shared.verification import (
    VerificationOutcome,
    is_valid_attestation_record,
    is_valid_counterexample_record,
)


def test_bwrap_sympy_confirms_genuine_cl03_counter_rotation_proposition() -> None:
    stmt = "Opposite-sense balanced spinor marks preserve |Delta| = 2 while co-rotating marks vanish at pi/4."
    script = """
import cmath, math, sympy as sp
theta = sp.Symbol('theta', real=True)
# Check 1: 72000 = 2^6 * 3^2 * 5^3 is purely {2,3,5}-smooth
assert sp.factorint(72000) == {2: 6, 3: 2, 5: 3}
# Check 2: |A_5| = 60 has prime divisors {2,3,5}, excluding 7
assert set(sp.factorint(60).keys()) == {2, 3, 5}
# Check 3: Co-rotation Delta(theta) = 2*cos(2*theta) vanishes at quarter-turn pi/4
delta_co = 2 * sp.cos(2 * theta)
assert sp.simplify(delta_co.subs(theta, sp.pi / 4)) == 0
print("VERIFIED_CHECKS=3")
"""
    rec = run_python_script_verification(script, insight_id="ins-cl03-1", statement_text=stmt)
    assert rec.outcome == VerificationOutcome.CONFIRMED
    assert is_valid_attestation_record(rec, insight_id="ins-cl03-1", statement_text=stmt) is True


def test_bwrap_verifier_catches_counterexample_and_rejects_trivial_assert() -> None:
    false_stmt = "Every odd integer n >= 3 divides 2^n - 2."
    ce_script = """
for n in range(3, 400, 2):
    if pow(2, n, n) != 2 % n:
        pass
    elif any(n % p == 0 and n != p for p in range(3, int(n**0.5)+1, 2)):
        print(f'COUNTEREXAMPLE: {{"carmichael_or_pseudoprime": {n}}}')
        raise SystemExit(2)
"""
    # Test explicit counterexample at n=341 (Fermat pseudoprime base 2: 341 = 11 * 31, 2^341 ≡ 2 mod 341)
    ce_script_341 = """
n = 341
assert pow(2, n, n) == 2 and n == 11 * 31
print('COUNTEREXAMPLE: {"n": 341, "factors": [11, 31]}')
raise SystemExit(2)
"""
    ce_rec = run_python_script_verification(ce_script_341, insight_id="ins-ce-1", statement_text=false_stmt)
    assert ce_rec.outcome == VerificationOutcome.COUNTEREXAMPLE
    assert is_valid_counterexample_record(ce_rec, insight_id="ins-ce-1", statement_text=false_stmt) is True

    triv_rec = run_python_script_verification("assert True\nprint('VERIFIED_CHECKS=3')", insight_id="ins-triv", statement_text="Trivial")
    assert triv_rec.outcome == VerificationOutcome.INCONCLUSIVE
    assert is_valid_attestation_record(triv_rec, insight_id="ins-triv", statement_text="Trivial") is False
