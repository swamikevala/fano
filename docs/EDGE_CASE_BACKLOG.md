# Fano v3 Persistent Edge-Case & Hardening Backlog

This persistent backlog records deep, low-probability concurrency, schema, and edge-case items surfaced during two-model (`Codex` + `Claude` + `Gemini`) design and code reviews that were intentionally deferred past the initial launch so core research delivery stays fast and reliable.

During autonomous background operation, `fano reflect` reads the structured JSON manifest below alongside live research telemetry to prioritize and schedule post-launch hardening orders under the two-model `framework.md` gate.

```json
{
  "schema_version": "fano-edge-backlog-1.0",
  "items": [
    {
      "id": "EDGE-001",
      "module": "shared/graph.py",
      "severity": "low",
      "status": "open",
      "source_review": "FANO-012-r2/codex_review_verdict_3.txt#3 & FANO-012B-r1/read_verdict.txt#1-2",
      "summary": "Coordinate KnowledgeGraph cache publication with simultaneous store.close() or cancellation mid-COMMIT.",
      "remedy": "Stage graph snapshot inside StateStore._exclusive() and mark project cache dirty if CancelledError interrupts COMMIT settlement."
    },
    {
      "id": "EDGE-002",
      "module": "shared/graph.py",
      "severity": "low",
      "status": "open",
      "source_review": "FANO-012-r2/codex_review_verdict_3.txt#1 & FANO-012B-r1/read_verdict.txt#5",
      "summary": "Persist durable is_repair column on SPAWNED_FROM edges across witness replacement and edge reconciliation.",
      "remedy": "Add is_repair INTEGER DEFAULT 0 on graph_edges set on first insertion when target is already refuted, and delete only stale edges in sync_entity_edges."
    },
    {
      "id": "EDGE-003",
      "module": "shared/graph.py",
      "severity": "note",
      "status": "open",
      "source_review": "FANO-012B-r1/read_verdict.txt#6",
      "summary": "Split shared/graph.py (~1,126 lines) into shared/graph.py (storage/topology) and shared/graph_scoring.py (fruitfulness/breakers) to stay under the 800-line guideline.",
      "remedy": "Extract FruitfulnessReport, compute_fruitfulness, and evaluate_circuit_breakers into shared/graph_scoring.py re-exported by shared/graph.py."
    },
    {
      "id": "EDGE-004",
      "module": "shared/verification.py",
      "severity": "low",
      "status": "open",
      "source_review": "FANO-009B-r1/codex_review_verdict.txt#3",
      "summary": "Expand structured finite verifiers beyond PG(2,2) Fano incidence to general Steiner systems, torsor cyclic carries, and bwrap-executed finite witness scripts.",
      "remedy": "Register verified finite witness runners backed by BwrapSandbox in shared/verification.py."
    },
    {
      "id": "EDGE-005",
      "module": "shared/store_v3.py",
      "severity": "low",
      "status": "open",
      "source_review": "FANO-011-r1/read_verdict.txt#6",
      "summary": "Support dual Devanagari + IAST transliteration query expansion in FTS5 search_source_chunks.",
      "remedy": "Keep unicode61 categories 'L* N* Co M*' for exact Devanagari vowel signs and add optional IAST<->Devanagari query normalization."
    }
  ]
}
```
