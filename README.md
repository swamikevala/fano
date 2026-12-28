# Fano Platform

A platform of autonomous agents for exploring mathematical structures through deep reasoning, external research, and living document synthesis.

## What It Is

Fano is a **research project assistant** — a human-AI collaborative workspace where:

1. **Explorer** discovers insights through multi-LLM consensus reasoning
2. **Researcher** validates and extends those insights with external evidence
3. **Documenter** synthesizes findings into a coherent, annotated document

The system is domain-agnostic. The same engine that explores Fano plane mathematics can investigate any intellectual domain — the difference is configuration, not machinery.

## Components

### `explorer/`
Pure LLM reasoning engine. Takes seed ideas, debates them through multi-round consensus, and produces categorized insights: attested, discarded, disputed, or interesting.

### `researcher/`
External evidence engine. Goes into the world — web search, papers, databases — to back up, refute, or extend Explorer insights.

### `documenter/`
Synthesis engine. Produces and maintains a living mathematical document that incorporates research evidence and user annotations.

### `control/`
Web UI for monitoring and managing all components.

### `orchestrator/`
Coordinates the Explorer → Researcher → Documenter pipeline.

### `llm/`
OpenRouter API client providing unified access to multiple LLM providers.

### `shared/`
Common utilities (logging, config, state) shared across all components.

## Setup

```bash
# 1. Clone and enter the repo
cd fano/repo

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# 3. Install (unified package via pyproject.toml)
pip install -e .

# 4. Configure API keys in .env
echo "OPENROUTER_API_KEY=your_key" > .env

# 5. Run the full pipeline
python -m orchestrator.run

# Or run components individually
python -m explorer.run
python -m researcher.run
python -m documenter.run
python -m control.run  # starts the web UI
```

## Architecture

See `docs/ARCHITECTURE_V2.md` for the full v2 architecture specification, including:
- System design principles
- Explorer / Researcher / Documenter engine specs
- Event bus and state store infrastructure
- Testing strategy

See `docs/DESIGN_SPEC.md` for detailed design specifications.

## Testing

```bash
pytest tests/ -v
```

The v2 test suite comprises 351+ unit and integration tests across all components.

## Status

| Component | Status |
|-----------|--------|
| Explorer | ✅ v2 implemented |
| Researcher | ✅ v2 implemented |
| Documenter | ✅ v2 implemented |
| Control | ✅ v2 implemented |
| Orchestrator | ✅ v2 implemented |
| LLM (OpenRouter) | ✅ v2 implemented |
| Auth (AD/LDAP) | ✅ Merged (2026-04-10) |
| v1 cleanup | ✅ 87k lines removed |

## Documentation

| File | Purpose |
|------|---------|
| `docs/ARCHITECTURE_V2.md` | Full system architecture |
| `docs/DESIGN_SPEC.md` | Detailed design specifications |
| `docs/main.md` | Documentation hub |
| `docs/requirements/` | Component-level requirement specs |
| `docs/requirements/index.md` | Requirements map |

---

*Platform maintained by the patron's research team. For questions or contributions, see `docs/` or open an issue.*
