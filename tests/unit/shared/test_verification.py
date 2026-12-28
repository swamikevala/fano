"""Unit tests for shared.verification (framework.md §5.2 #5 & §5.3)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from shared.models import Confidence, Insight, InsightStatus
from shared.verification import (
    EvidenceKind,
    EvidenceRecord,
    VerificationOutcome,
    VerificationRecord,
    is_insight_verified_for_current_statement,
    statement_digest,
    verify_fano_incidence,
    verify_structured_insight,
)

VALID_FANO_POINTS = [0, 1, 2, 3, 4, 5, 6]
VALID_FANO_LINES = [
    [0, 1, 3],
    [1, 2, 4],
    [2, 3, 5],
    [3, 4, 6],
    [4, 5, 0],
    [5, 6, 1],
    [6, 0, 2],
]


def _sample_insight(text: str, status: InsightStatus = InsightStatus.EXTRACTED, review_record: dict | None = None) -> Insight:
    now = datetime.now(timezone.utc)
    return Insight(
        id="ins-fano-001",
        project_id="proj-001",
        text=text,
        confidence=Confidence.HIGH,
        tags=["fano", "pg22"],
        source_thread_id=None,
        extraction_model="gemini",
        status=status,
        evaluation_scores={},
        dispute_count=0,
        transient_failure_count=0,
        review_record=review_record,
        blessed_at=now if status == InsightStatus.ATTESTED else None,
        incorporated_at=None,
        incorporated_in_section=None,
        created_at=now,
        updated_at=now,
    )


def test_statement_digest_preserves_case_symbols_and_normalizes_whitespace() -> None:
    d1 = statement_digest("  For all P in PG(2,2),  |L| = 3.\r\nNext line. ")
    d2 = statement_digest("For all P in PG(2,2), |L| = 3.\nNext   line.")
    assert d1 == d2
    assert len(d1) == 64

    # Mathematical case and symbol changes MUST alter the digest
    assert statement_digest("Point P lies on l") != statement_digest("point p lies on l")
    assert statement_digest("a + b = 0") != statement_digest("a - b = 0")


def test_verify_fano_incidence_confirms_valid_pg22() -> None:
    text = "The 7 cyclic difference triples mod 7 form PG(2,2)."
    rec = verify_fano_incidence(
        VALID_FANO_POINTS,
        VALID_FANO_LINES,
        source_insight_id="ins-fano-001",
        statement_text=text,
        assumptions=("unordered triples",),
    )
    assert rec.outcome == VerificationOutcome.CONFIRMED
    assert rec.witness is None
    assert rec.statement_digest == statement_digest(text)
    assert rec.evidence.kind == EvidenceKind.EXHAUSTIVE_ENUMERATION
    assert rec.evidence.details["checked_point_pairs"] == 21
    assert rec.evidence.details["checked_line_pairs"] == 21

    # Round-trip serialization
    rehydrated = VerificationRecord.from_dict(rec.to_dict())
    assert rehydrated == rec


def test_verify_fano_incidence_altered_line_produces_counterexample_witness() -> None:
    altered_lines = [list(line) for line in VALID_FANO_LINES]
    # Replace [0, 1, 3] with [0, 1, 4]: now pair (0, 3) has 0 lines and pair (1, 4) has 2 lines!
    altered_lines[0] = [0, 1, 4]
    rec = verify_fano_incidence(
        VALID_FANO_POINTS,
        altered_lines,
        source_insight_id="ins-fano-001",
        statement_text="Altered Fano candidate.",
    )
    assert rec.outcome == VerificationOutcome.COUNTEREXAMPLE
    assert rec.evidence.kind == EvidenceKind.COUNTEREXAMPLE_WITNESS
    assert rec.witness is not None
    assert rec.witness["violation"] == "point_pair_incidence"
    assert rec.witness["pair"] in ([0, 3], [0, 4], [1, 3], [1, 4])
    assert rec.witness["line_count"] != 1


@pytest.mark.parametrize(
    ("points", "lines", "expected_violation"),
    [
        ([0, 1, 2, 3, 4, 5], VALID_FANO_LINES, "invalid_point_set"),
        ([0, 1, 2, 3, 4, 5, 5], VALID_FANO_LINES, "invalid_point_set"),
        (VALID_FANO_POINTS, VALID_FANO_LINES[:6], "invalid_line_count"),
        (VALID_FANO_POINTS, [[0, 1]] + VALID_FANO_LINES[1:], "invalid_line_size"),
        (VALID_FANO_POINTS, [[0, 1, 1]] + VALID_FANO_LINES[1:], "duplicate_point_in_line"),
        (VALID_FANO_POINTS, [[0, 1, 99]] + VALID_FANO_LINES[1:], "unknown_point_in_line"),
        (VALID_FANO_POINTS, [VALID_FANO_LINES[1]] + VALID_FANO_LINES[1:], "duplicate_line"),
    ],
)
def test_verify_fano_incidence_structural_defects(points, lines, expected_violation: str) -> None:
    rec = verify_fano_incidence(
        points,
        lines,
        source_insight_id="ins-fano-001",
        statement_text="Defective structure.",
    )
    assert rec.outcome == VerificationOutcome.COUNTEREXAMPLE
    assert rec.witness is not None
    assert rec.witness["violation"] == expected_violation


def test_structured_insight_verifier_and_informal_rejection() -> None:
    unverified = _sample_insight("Pure prose conjecture without finite verification payload.")
    assert verify_structured_insight(unverified) is None

    # Informal evidence never counts as valid mathematical attestation
    digest = statement_digest(unverified.text)
    informal_ev = EvidenceRecord(
        kind=EvidenceKind.INFORMAL_ARGUMENT,
        statement_digest=digest,
        domain="informal",
        assumptions=(),
        dependencies=(),
        source_insight_id=unverified.id,
        details={},
        limitations="Informal sketch only.",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    informal_ver = VerificationRecord(
        outcome=VerificationOutcome.CONFIRMED,
        statement_digest=digest,
        verifier="manual",
        evidence=informal_ev,
        witness=None,
        verified_at=datetime.now(timezone.utc).isoformat(),
    )
    spoofed = _sample_insight(
        unverified.text,
        status=InsightStatus.ATTESTED,
        review_record={"verification": informal_ver.to_dict()},
    )
    assert is_insight_verified_for_current_statement(spoofed) is False


@pytest.mark.parametrize(
    "bad_statement",
    [
        "These seven triples do not form a Fano plane.",
        "The triadic decomposition reveals hidden algebraic symmetry.",
        "The 7 cyclic triples mod 7 form PG(2,2). Also every even integer > 2 is prime.",
        "The triples [0, 1, 4] and six others form the Fano plane PG(2,2).",
        "The 7 cyclic triples {i, i+1, i+2} mod 7 satisfy PG(2,2) Fano plane axioms.",
        "Every line of the Fano plane is incident with four points.",
        "These seven triples form a Fano plane and 2 = 3.",
        "These seven triples form a Fano plane.",  # without embedded spec!
    ],
)
def test_verify_fano_incidence_rejects_negated_unrelated_or_mismatched_prose(bad_statement: str) -> None:
    rec = verify_fano_incidence(
        VALID_FANO_POINTS,
        VALID_FANO_LINES,
        source_insight_id="ins-fano-001",
        statement_text=bad_statement,
    )
    assert rec.outcome == VerificationOutcome.INCONCLUSIVE
    assert rec.evidence.kind == EvidenceKind.INFORMAL_ARGUMENT


def test_verify_fano_incidence_handles_null_or_non_sequence_line_without_raising() -> None:
    bad_lines = [None] + [list(line) for line in VALID_FANO_LINES[1:]]  # type: ignore[list-item]
    rec = verify_fano_incidence(
        VALID_FANO_POINTS,
        bad_lines,  # type: ignore[arg-type]
        source_insight_id="ins-fano-001",
        statement_text="The 7 triples form the Fano plane PG(2,2).",
    )
    assert rec.outcome == VerificationOutcome.EXECUTION_FAILURE
    assert "list or tuple" in rec.evidence.details["error"]


@pytest.mark.parametrize(
    "bad_text",
    [
        # Canonical prose + false embedded proposition
        'These seven triples form a Fano plane.\n```json\n{"kind":"fano_incidence","proposition":"Every line contains four points.","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}\n```',
        # Pure JSON with false outer proposition + true inner proposition
        '{"proposition":"2 = 3","verification_spec":{"kind":"fano_incidence","proposition":"fano_plane_pg22","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}}',
    ],
)
def test_embedded_or_outer_false_json_proposition_is_rejected(bad_text: str) -> None:
    ins = _sample_insight(bad_text)
    rec = verify_structured_insight(ins)
    assert rec is not None
    assert rec.outcome == VerificationOutcome.INCONCLUSIVE


def test_boolean_false_point_not_confused_with_integer_zero() -> None:
    bad_lines = [[False, 1, 3]] + [list(line) for line in VALID_FANO_LINES[1:]]
    rec = verify_fano_incidence(
        VALID_FANO_POINTS,
        bad_lines,
        source_insight_id="ins-fano-001",
        statement_text="The 7 cyclic difference triples mod 7 form PG(2,2).",
    )
    assert rec.outcome == VerificationOutcome.COUNTEREXAMPLE
    assert rec.witness is not None
    assert rec.witness["violation"] == "unknown_point_in_line"



@pytest.mark.parametrize(
    "dup_or_free_var_text",
    [
        # Attempt 4 Finding 1 exact reproduction: duplicate proposition key
        '{"proposition":"2 = 3","kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}',
        # Attempt 4 Finding 1 exact reproduction: duplicate lines key concealing defective [[false,1,3]]
        '{"lines":[[false,1,3]],"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}',
        # Nested duplicate key inside verification_spec and inside fenced block
        'These seven triples form a Fano plane.\n```json\n{"verification_spec":{"proposition":"2 = 3","proposition":"fano_plane_pg22","kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}}\n```',
        # Attempt 4 Finding 2 exact reproduction: mixed-case free variable I in {i, I+1, i+3}
        'The 7 cyclic triples {i, I+1, i+3} mod 7 form a Fano plane.\n```json\n{"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}\n```',
        'The 7 cyclic triples {I, i+1, i+3} mod 7 form a Fano plane.\n```json\n{"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}\n```',
    ],
)
def test_duplicate_json_keys_and_mixed_case_free_variables_rejected(dup_or_free_var_text: str) -> None:
    ins = _sample_insight(dup_or_free_var_text)
    rec = verify_structured_insight(ins)
    assert rec is not None
    assert rec.outcome == VerificationOutcome.INCONCLUSIVE
    direct = verify_fano_incidence(
        VALID_FANO_POINTS,
        VALID_FANO_LINES,
        source_insight_id=ins.id,
        statement_text=dup_or_free_var_text,
    )
    assert direct.outcome == VerificationOutcome.INCONCLUSIVE
