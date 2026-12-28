"""Mathematical statement digests, evidence records, and finite structure verifiers.

Implements framework.md §5.2 #5 and §5.3: consensus votes constitute an assessment,
never mathematical proof. Promotion to InsightStatus.ATTESTED requires an independent
CONFIRMED VerificationRecord with type-strict point identity, exact agreement with any
embedded specification, zero unverified assumptions, and a complete canonical proposition
established by the verifier.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from itertools import combinations
from typing import Any, Sequence

from shared.models import Insight, InsightStatus

_FENCED_BLOCK_RE = re.compile(
    r"```([^\n`]*)\n(.*?)\n\s*```",
    re.DOTALL,
)
_CYCLIC_MOD7_PROPOSITION_RE = re.compile(
    r"^(?i:the (?:7|seven) cyclic(?: difference)? triples)"
    r"(?: \{\s*i\s*,\s*i\s*\+\s*([0-9]+)\s*,\s*i\s*\+\s*([0-9]+)\s*\})?"
    r" (?i:mod 7 (?:form|satisfy) "
    r"(?:(?:a|the) )?(?:fano plane(?: pg\(2,2\))?(?: axioms)?|pg\(2,2\)(?: fano plane(?: axioms)?)?))$",
)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_json_constant(const: str) -> Any:
    raise ValueError(f"Unsupported non-finite JSON constant: {const!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_json_constant,
    )
_BOUND_SPEC_PROPOSITION_RE = re.compile(
    r"^(?:these|the|the supplied) (?:7|seven) (?:triples|lines)"
    r" (?:form|satisfy) "
    r"(?:(?:a|the) )?(?:fano plane(?: pg\(2,2\))?(?: axioms)?|pg\(2,2\)(?: fano plane(?: axioms)?)?)$",
    re.IGNORECASE,
)
_ALLOWED_EMBEDDED_SPEC_KEYS = frozenset({
    "kind", "proposition", "points", "lines",
})


def statement_digest(text: str) -> str:
    """Compute canonical 64-hex SHA-256 digest of a mathematical statement.

    Normalizes CRLF/CR line endings to LF, strips outer whitespace, and collapses
    internal whitespace runs to single ASCII spaces while preserving exact case
    and mathematical symbols.
    """
    if not isinstance(text, str):
        raise TypeError("statement text must be a str")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_valid_point_atom(value: Any) -> bool:
    """Only exact int (excluding bool) or nonblank str atoms are valid point labels."""
    if type(value) is int:
        return True
    if type(value) is str and bool(value.strip()):
        return True
    return False


def _point_key(value: Any) -> tuple[type, Any]:
    """Type-tagged point identity so False != 0, True != 1, and 0.0 != 0."""
    return (type(value), value)


class EvidenceKind(str, Enum):
    REPLAYED_COMPUTATION = "replayed_computation"
    EXHAUSTIVE_ENUMERATION = "exhaustive_enumeration"
    FORMAL_CHECK = "formal_check"
    COUNTEREXAMPLE_WITNESS = "counterexample_witness"
    BOUNDED_SEARCH = "bounded_search"
    INFORMAL_ARGUMENT = "informal_argument"


class VerificationOutcome(str, Enum):
    CONFIRMED = "confirmed"
    COUNTEREXAMPLE = "counterexample"
    INCONCLUSIVE = "inconclusive"
    EXECUTION_FAILURE = "execution_failure"
    ISOLATION_UNAVAILABLE = "isolation_unavailable"


ATTESTING_EVIDENCE_KINDS: frozenset[EvidenceKind] = frozenset({
    EvidenceKind.REPLAYED_COMPUTATION,
    EvidenceKind.EXHAUSTIVE_ENUMERATION,
    EvidenceKind.FORMAL_CHECK,
})


@dataclass(frozen=True)
class EvidenceRecord:
    kind: EvidenceKind
    statement_digest: str
    domain: str
    assumptions: tuple[str, ...]
    dependencies: tuple[str, ...]
    source_insight_id: str
    details: dict[str, Any]
    limitations: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "statement_digest": self.statement_digest,
            "domain": self.domain,
            "assumptions": list(self.assumptions),
            "dependencies": list(self.dependencies),
            "source_insight_id": self.source_insight_id,
            "details": dict(self.details),
            "limitations": self.limitations,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvidenceRecord:
        if not isinstance(raw, dict):
            raise ValueError("EvidenceRecord requires a dict")
        return cls(
            kind=EvidenceKind(raw["kind"]),
            statement_digest=str(raw["statement_digest"]),
            domain=str(raw.get("domain", "")),
            assumptions=tuple(str(x) for x in raw.get("assumptions", [])),
            dependencies=tuple(str(x) for x in raw.get("dependencies", [])),
            source_insight_id=str(raw["source_insight_id"]),
            details=dict(raw.get("details", {})),
            limitations=str(raw.get("limitations", "")),
            created_at=str(raw.get("created_at", "")),
        )


@dataclass(frozen=True)
class VerificationRecord:
    outcome: VerificationOutcome
    statement_digest: str
    verifier: str
    evidence: EvidenceRecord
    witness: dict[str, Any] | None
    verified_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "statement_digest": self.statement_digest,
            "verifier": self.verifier,
            "evidence": self.evidence.to_dict(),
            "witness": dict(self.witness) if self.witness is not None else None,
            "verified_at": self.verified_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VerificationRecord:
        if not isinstance(raw, dict):
            raise ValueError("VerificationRecord requires a dict")
        witness_raw = raw.get("witness")
        return cls(
            outcome=VerificationOutcome(raw["outcome"]),
            statement_digest=str(raw["statement_digest"]),
            verifier=str(raw.get("verifier", "")),
            evidence=EvidenceRecord.from_dict(raw["evidence"]),
            witness=dict(witness_raw) if isinstance(witness_raw, dict) else None,
            verified_at=str(raw.get("verified_at", "")),
        )


def _canonicalize_typed_structure(
    points: Sequence[Any],
    lines: Sequence[Sequence[Any]],
) -> tuple[frozenset[tuple[type, Any]], frozenset[frozenset[tuple[type, Any]]]] | None:
    if not isinstance(points, (list, tuple)) or not isinstance(lines, (list, tuple)):
        return None
    if any(not _is_valid_point_atom(p) for p in points):
        return None
    pset = frozenset(_point_key(p) for p in points)
    if len(points) != len(pset):
        return None
    lsets: list[frozenset[tuple[type, Any]]] = []
    for line in lines:
        if not isinstance(line, (list, tuple)):
            return None
        if any(not _is_valid_point_atom(x) for x in line):
            return None
        ls = frozenset(_point_key(x) for x in line)
        if len(line) != len(ls):
            return None
        lsets.append(ls)
    fset = frozenset(lsets)
    if len(fset) != len(lsets):
        return None
    return pset, fset


def _unwrap_spec_dict(parsed: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Unwrap supported JSON specification shapes while validating every proposition level."""
    propositions: list[Any] = []
    if "proposition" in parsed:
        propositions.append(parsed["proposition"])

    if "verification_spec" in parsed:
        if not isinstance(parsed["verification_spec"], dict):
            return None, "verification_spec must be a JSON object."
        extra_outer = set(parsed.keys()) - {"verification_spec", "proposition"}
        if extra_outer:
            return None, f"Unsupported outer JSON keys: {sorted(extra_outer)}"
        inner = dict(parsed["verification_spec"])
        if "proposition" in inner:
            propositions.append(inner["proposition"])
    elif "fano_incidence" in parsed:
        if not isinstance(parsed["fano_incidence"], dict):
            return None, "fano_incidence must be a JSON object."
        extra_outer = set(parsed.keys()) - {"fano_incidence", "proposition"}
        if extra_outer:
            return None, f"Unsupported outer JSON keys: {sorted(extra_outer)}"
        inner_raw = dict(parsed["fano_incidence"])
        if "proposition" in inner_raw:
            propositions.append(inner_raw["proposition"])
        if "kind" in inner_raw and inner_raw["kind"] != "fano_incidence":
            return None, "Mismatched inner kind in fano_incidence specification."
        inner = {"kind": "fano_incidence", **inner_raw}
    elif parsed.get("kind") == "fano_incidence":
        inner = dict(parsed)
    else:
        return None, None

    unknown_inner = set(inner.keys()) - _ALLOWED_EMBEDDED_SPEC_KEYS
    if unknown_inner:
        return None, f"Unsupported fields in verification specification: {sorted(unknown_inner)}"

    for prop in propositions:
        if type(prop) is not str or prop != "fano_plane_pg22":
            return None, f"Unsupported or false embedded proposition: {prop!r}"

    if propositions:
        inner["proposition"] = "fano_plane_pg22"
    return inner, None


def _parse_embedded_spec(text: str) -> tuple[str, dict[str, Any] | None, str | None]:
    """Extract (prose_without_fence, spec_dict_or_None, parse_error_or_None)."""
    fences = list(_FENCED_BLOCK_RE.finditer(text))
    if len(fences) > 1:
        return "", None, "Multiple code fences in statement text are ambiguous."

    if len(fences) == 1:
        tag = fences[0].group(1).strip().lower()
        if tag not in ("fano_verify", "json"):
            return "", None, f"Unsupported code fence tag: {tag!r}"
        body = fences[0].group(2).strip()
        prose = (text[:fences[0].start()] + " " + text[fences[0].end():]).strip()
        if "`" in prose:
            return "", None, "Extra backticks outside structured verification block."
        try:
            parsed = _strict_json_loads(body)
        except (ValueError, TypeError) as exc:
            return prose, None, f"Malformed JSON in structured verification block: {exc}"
        if not isinstance(parsed, dict):
            return prose, None, "Structured verification block must be a JSON object."
        spec, err = _unwrap_spec_dict(parsed)
        if err is not None:
            return prose, None, err
        if spec is None:
            return prose, None, "JSON block does not contain a supported verification specification."
        return prose, spec, None

    stripped = text.strip()
    if "`" in stripped:
        return stripped, None, "Malformed or unclosed code fence in statement text."
    if stripped.startswith("{"):
        try:
            parsed = _strict_json_loads(stripped)
        except (ValueError, TypeError) as exc:
            return "", None, f"Malformed JSON statement: {exc}"
        if not isinstance(parsed, dict):
            return "", None, "JSON statement must be an object."
        spec, err = _unwrap_spec_dict(parsed)
        if err is not None:
            return "", None, err
        if spec is None:
            return "", None, "JSON statement does not contain a supported verification specification."
        return "", spec, None

    return stripped, None, None


def _verify_complete_proposition_binding(
    statement_text: str,
    checked_points: frozenset[tuple[type, Any]],
    checked_lines: frozenset[frozenset[tuple[type, Any]]],
) -> tuple[bool, str]:
    """Ensure the verifier establishes the COMPLETE mathematical content of statement_text."""
    prose, embedded_spec, parse_err = _parse_embedded_spec(statement_text)
    if parse_err is not None:
        return False, parse_err

    has_embedded_spec = embedded_spec is not None
    if embedded_spec is not None:
        if embedded_spec.get("kind") != "fano_incidence":
            return False, "Embedded specification kind is not 'fano_incidence'."
        if "proposition" in embedded_spec and (
            type(embedded_spec["proposition"]) is not str
            or embedded_spec["proposition"] != "fano_plane_pg22"
        ):
            return False, "Embedded specification proposition is not 'fano_plane_pg22'."
        emb_canon = _canonicalize_typed_structure(
            embedded_spec.get("points"),  # type: ignore[arg-type]
            embedded_spec.get("lines"),   # type: ignore[arg-type]
        )
        if emb_canon is None:
            return False, "Embedded specification points/lines contain invalid types or duplicates."
        if emb_canon != (checked_points, checked_lines):
            return False, "Embedded specification points/lines disagree with checked verification inputs."

    if not prose:
        if (
            has_embedded_spec
            and embedded_spec is not None
            and type(embedded_spec.get("proposition")) is str
            and embedded_spec.get("proposition") == "fano_plane_pg22"
        ):
            return True, ""
        return False, "Pure JSON specification lacks 'proposition': 'fano_plane_pg22'."

    norm_prose = re.sub(r"\s+", " ", prose).strip()
    norm_prose = re.sub(r"^(?:theorem|proposition|lemma|claim)\s*:\s*", "", norm_prose, flags=re.IGNORECASE).strip()
    if norm_prose.endswith("."):
        norm_prose = norm_prose[:-1].strip()

    if any(sep in norm_prose for sep in (".", ";", "!", "?")):
        return False, "Multi-sentence statements exceed single finite-incidence proposition."

    expected_z7_points = frozenset(_point_key(i) for i in range(7))

    m_cyc = _CYCLIC_MOD7_PROPOSITION_RE.match(norm_prose)
    if m_cyc is not None:
        if checked_points != expected_z7_points:
            return False, "Cyclic mod 7 proposition requires exact integer point set {0, 1, 2, 3, 4, 5, 6}."
        if m_cyc.group(1) is not None and m_cyc.group(2) is not None:
            a = int(m_cyc.group(1))
            b = int(m_cyc.group(2))
            expected_orbit = frozenset(
                frozenset((_point_key(i % 7), _point_key((i + a) % 7), _point_key((i + b) % 7)))
                for i in range(7)
            )
            if len(expected_orbit) != 7 or any(len(t) != 3 for t in expected_orbit):
                return False, f"Cyclic formula {{i, i+{a}, i+{b}}} mod 7 does not generate 7 size-3 triples."
            if checked_lines != expected_orbit:
                return False, f"Checked lines do not match cyclic formula {{i, i+{a}, i+{b}}} mod 7."
            return True, ""
        else:
            orbit_13 = frozenset(
                frozenset((_point_key(i % 7), _point_key((i + 1) % 7), _point_key((i + 3) % 7)))
                for i in range(7)
            )
            orbit_23 = frozenset(
                frozenset((_point_key(i % 7), _point_key((i + 2) % 7), _point_key((i + 3) % 7)))
                for i in range(7)
            )
            if checked_lines not in (orbit_13, orbit_23):
                return False, "Checked lines are not one of the cyclic difference-set Fano orbits mod 7."
            return True, ""

    if _BOUND_SPEC_PROPOSITION_RE.match(norm_prose) is not None:
        if not has_embedded_spec:
            return False, "Demonstrative Fano proposition ('these 7 triples...') requires an embedded fano_incidence specification."
        return True, ""

    return False, "Statement contains unverified or non-canonical mathematical prose beyond the checked finite incidence."


def verify_fano_incidence(
    points: Sequence[Any],
    lines: Sequence[Sequence[Any]],
    *,
    source_insight_id: str,
    statement_text: str,
    assumptions: Sequence[str] = (),
    dependencies: Sequence[str] = (),
) -> VerificationRecord:
    """Independently check whether (points, lines) forms a PG(2,2) Fano plane
    with type-strict point identity and complete proposition binding.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    digest = statement_digest(statement_text)
    domain = "PG(2,2) finite incidence structure (7 points, 7 lines)"
    limitations = (
        "Verifies only the supplied finite 7-point, 7-line incidence structure "
        "for a matching canonical proposition."
    )

    def _exec_fail(reason: str, extra: dict[str, Any] | None = None) -> VerificationRecord:
        details = {"error": reason, **(extra or {})}
        ev = EvidenceRecord(
            kind=EvidenceKind.REPLAYED_COMPUTATION,
            statement_digest=digest,
            domain=domain,
            assumptions=tuple(assumptions),
            dependencies=tuple(dependencies),
            source_insight_id=source_insight_id,
            details=details,
            limitations=reason,
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.EXECUTION_FAILURE,
            statement_digest=digest,
            verifier="fano_pg22_exhaustive_v1",
            evidence=ev,
            witness=None,
            verified_at=now_iso,
        )

    def _refute(witness: dict[str, Any]) -> VerificationRecord:
        ev = EvidenceRecord(
            kind=EvidenceKind.COUNTEREXAMPLE_WITNESS,
            statement_digest=digest,
            domain=domain,
            assumptions=tuple(assumptions),
            dependencies=tuple(dependencies),
            source_insight_id=source_insight_id,
            details={"witness": witness},
            limitations=limitations,
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.COUNTEREXAMPLE,
            statement_digest=digest,
            verifier="fano_pg22_exhaustive_v1",
            evidence=ev,
            witness=witness,
            verified_at=now_iso,
        )

    if not isinstance(points, (list, tuple)):
        return _exec_fail("points must be a list or tuple")
    if not isinstance(lines, (list, tuple)):
        return _exec_fail("lines must be a list or tuple")

    for idx, elem in enumerate(lines):
        if not isinstance(elem, (list, tuple)):
            return _exec_fail(
                "each line must be a list or tuple of points",
                {"line_index": idx, "line_value": repr(elem)},
            )

    pts = list(points)
    invalid_pt_atoms = [p for p in pts if not _is_valid_point_atom(p)]
    if invalid_pt_atoms:
        return _refute({
            "violation": "invalid_point_set",
            "point_count": len(pts),
            "invalid_points": [repr(p) for p in invalid_pt_atoms],
        })

    typed_pts = [_point_key(p) for p in pts]
    distinct_typed_pts = set(typed_pts)
    if len(pts) != 7 or len(distinct_typed_pts) != 7:
        return _refute({
            "violation": "invalid_point_set",
            "point_count": len(pts),
            "distinct_point_count": len(distinct_typed_pts),
            "points": pts,
        })

    raw_lines = [list(line) for line in lines]
    if len(raw_lines) != 7:
        return _refute({
            "violation": "invalid_line_count",
            "line_count": len(raw_lines),
        })

    typed_line_sets: list[frozenset[tuple[type, Any]]] = []
    seen_lines: dict[frozenset[tuple[type, Any]], int] = {}
    for idx, line in enumerate(raw_lines):
        if len(line) != 3:
            return _refute({
                "violation": "invalid_line_size",
                "line_index": idx,
                "line": line,
                "size": len(line),
            })
        unknown = [
            p for p in line
            if not _is_valid_point_atom(p) or _point_key(p) not in distinct_typed_pts
        ]
        if unknown:
            return _refute({
                "violation": "unknown_point_in_line",
                "line_index": idx,
                "line": [p if _is_valid_point_atom(p) else repr(p) for p in line],
                "unknown_points": [p if _is_valid_point_atom(p) else repr(p) for p in unknown],
            })
        lset = frozenset(_point_key(p) for p in line)
        if len(lset) != 3:
            return _refute({
                "violation": "duplicate_point_in_line",
                "line_index": idx,
                "line": line,
            })
        if lset in seen_lines:
            return _refute({
                "violation": "duplicate_line",
                "line_indices": [seen_lines[lset], idx],
                "line": line,
            })
        seen_lines[lset] = idx
        typed_line_sets.append(lset)

    # Exhaustively check all C(7, 2) = 21 unordered distinct point pairs using type-strict keys
    checked_point_pairs = 0
    for (i_p, tk_p), (i_q, tk_q) in combinations(enumerate(typed_pts), 2):
        checked_point_pairs += 1
        containing = [idx for idx, lset in enumerate(typed_line_sets) if tk_p in lset and tk_q in lset]
        if len(containing) != 1:
            return _refute({
                "violation": "point_pair_incidence",
                "pair": [pts[i_p], pts[i_q]],
                "line_count": len(containing),
                "containing_line_indices": containing,
                "containing_lines": [raw_lines[i] for i in containing],
            })

    # Exhaustively check all C(7, 2) = 21 unordered distinct line pairs using type-strict keys
    checked_line_pairs = 0
    for i, j in combinations(range(7), 2):
        checked_line_pairs += 1
        inter = [pts[k] for k, tk in enumerate(typed_pts) if tk in typed_line_sets[i] and tk in typed_line_sets[j]]
        if len(inter) != 1:
            return _refute({
                "violation": "line_pair_intersection",
                "line_indices": [i, j],
                "lines": [raw_lines[i], raw_lines[j]],
                "intersection": inter,
                "intersection_size": len(inter),
            })

    prop_ok, prop_reason = _verify_complete_proposition_binding(
        statement_text,
        frozenset(distinct_typed_pts),
        frozenset(typed_line_sets),
    )
    if not prop_ok:
        ev = EvidenceRecord(
            kind=EvidenceKind.INFORMAL_ARGUMENT,
            statement_digest=digest,
            domain=domain,
            assumptions=tuple(assumptions),
            dependencies=tuple(dependencies),
            source_insight_id=source_insight_id,
            details={
                "structure_valid": True,
                "proposition_bound": False,
                "reason": prop_reason,
            },
            limitations=prop_reason,
            created_at=now_iso,
        )
        return VerificationRecord(
            outcome=VerificationOutcome.INCONCLUSIVE,
            statement_digest=digest,
            verifier="fano_pg22_exhaustive_v1",
            evidence=ev,
            witness=None,
            verified_at=now_iso,
        )

    ev = EvidenceRecord(
        kind=EvidenceKind.EXHAUSTIVE_ENUMERATION,
        statement_digest=digest,
        domain=domain,
        assumptions=tuple(assumptions),
        dependencies=tuple(dependencies),
        source_insight_id=source_insight_id,
        details={
            "point_count": 7,
            "line_count": 7,
            "checked_point_pairs": checked_point_pairs,
            "checked_line_pairs": checked_line_pairs,
            "points": pts,
            "lines": raw_lines,
            "exclusions": [],
        },
        limitations=limitations,
        created_at=now_iso,
    )
    return VerificationRecord(
        outcome=VerificationOutcome.CONFIRMED,
        statement_digest=digest,
        verifier="fano_pg22_exhaustive_v1",
        evidence=ev,
        witness=None,
        verified_at=now_iso,
    )


def verify_structured_insight(insight: Insight) -> VerificationRecord | None:
    """Run deterministic finite verification if insight carries a structured spec."""
    _, spec, parse_err = _parse_embedded_spec(insight.text)
    if parse_err is not None:
        stripped = insight.text.strip()
        if "`" in insight.text or stripped.startswith("{"):
            now_iso = datetime.now(timezone.utc).isoformat()
            digest = statement_digest(insight.text)
            ev = EvidenceRecord(
                kind=EvidenceKind.INFORMAL_ARGUMENT,
                statement_digest=digest,
                domain="PG(2,2) finite incidence structure",
                assumptions=(),
                dependencies=(),
                source_insight_id=insight.id,
                details={"error": parse_err},
                limitations=parse_err,
                created_at=now_iso,
            )
            return VerificationRecord(
                outcome=VerificationOutcome.INCONCLUSIVE,
                statement_digest=digest,
                verifier="fano_pg22_exhaustive_v1",
                evidence=ev,
                witness=None,
                verified_at=now_iso,
            )
        return None
    if spec is None:
        return None

    if spec.get("kind") == "fano_incidence":
        return verify_fano_incidence(
            spec.get("points"),  # type: ignore[arg-type]
            spec.get("lines"),   # type: ignore[arg-type]
            source_insight_id=insight.id,
            statement_text=insight.text,
        )
    return None


def is_valid_attestation_record(
    verification: VerificationRecord,
    *,
    insight_id: str,
    statement_text: str,
) -> bool:
    """True iff verification establishes the complete current statement_text for insight_id."""
    curr_digest = statement_digest(statement_text)
    if not (
        verification.outcome == VerificationOutcome.CONFIRMED
        and verification.evidence.kind in ATTESTING_EVIDENCE_KINDS
        and verification.evidence.assumptions == ()
        and verification.evidence.dependencies == ()
        and verification.evidence.source_insight_id == insight_id
        and verification.statement_digest == curr_digest
        and verification.evidence.statement_digest == curr_digest
    ):
        return False

    if verification.verifier not in ("fano_pg22_exhaustive_v1", "bwrap_python_sympy_v1"):
        return False
    if verification.verifier == "fano_pg22_exhaustive_v1":
        rec_points = verification.evidence.details.get("points")
        rec_lines = verification.evidence.details.get("lines")
        rechecked = verify_fano_incidence(
            rec_points,  # type: ignore[arg-type]
            rec_lines,   # type: ignore[arg-type]
            source_insight_id=insight_id,
            statement_text=statement_text,
        )
        if rechecked.outcome != VerificationOutcome.CONFIRMED:
            return False
    elif verification.verifier == "bwrap_python_sympy_v1":
        script = verification.evidence.details.get("script")
        if not isinstance(script, str) or not script.strip():
            return False
        from shared.sandbox_verifier import run_python_script_verification
        rechecked_py = run_python_script_verification(
            script,
            insight_id=insight_id,
            statement_text=statement_text,
        )
        if rechecked_py.outcome != VerificationOutcome.CONFIRMED:
            return False

    _, embedded_spec, parse_err = _parse_embedded_spec(statement_text)
    if parse_err is not None:
        return False
    if embedded_spec is not None and embedded_spec.get("kind") == "fano_incidence":
        embedded_check = verify_fano_incidence(
            embedded_spec.get("points"),  # type: ignore[arg-type]
            embedded_spec.get("lines"),   # type: ignore[arg-type]
            source_insight_id=insight_id,
            statement_text=statement_text,
        )
        if embedded_check.outcome != VerificationOutcome.CONFIRMED:
            return False

    return True


def is_valid_counterexample_record(
    verification: VerificationRecord,
    *,
    insight_id: str,
    statement_text: str,
) -> bool:
    """True iff verification is a checked COUNTEREXAMPLE bound to insight_id and current statement_text."""
    curr_digest = statement_digest(statement_text)
    if not (
        verification.outcome == VerificationOutcome.COUNTEREXAMPLE
        and verification.evidence.kind == EvidenceKind.COUNTEREXAMPLE_WITNESS
        and isinstance(verification.witness, dict)
        and bool(verification.witness)
        and verification.evidence.source_insight_id == insight_id
        and verification.statement_digest == curr_digest
        and verification.evidence.statement_digest == curr_digest
    ):
        return False

    _, embedded_spec, parse_err = _parse_embedded_spec(statement_text)
    if parse_err is not None:
        return False
    if embedded_spec is not None and embedded_spec.get("kind") == "fano_incidence":
        embedded_check = verify_fano_incidence(
            embedded_spec.get("points"),  # type: ignore[arg-type]
            embedded_spec.get("lines"),   # type: ignore[arg-type]
            source_insight_id=insight_id,
            statement_text=statement_text,
        )
        if embedded_check.outcome != VerificationOutcome.COUNTEREXAMPLE:
            return False

    return True


def is_insight_verified_for_current_statement(insight: Insight) -> bool:
    """True iff insight is ATTESTED with CONFIRMED non-informal evidence matching insight.text."""
    if insight.status != InsightStatus.ATTESTED:
        return False
    if not isinstance(insight.review_record, dict):
        return False
    raw_ver = insight.review_record.get("verification")
    if not isinstance(raw_ver, dict):
        return False
    try:
        record = VerificationRecord.from_dict(raw_ver)
    except (KeyError, TypeError, ValueError):
        return False
    return is_valid_attestation_record(
        record,
        insight_id=insight.id,
        statement_text=insight.text,
    )
