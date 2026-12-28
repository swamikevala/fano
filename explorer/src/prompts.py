"""Prompt template functions for the Explorer Engine.

All prompts are built from project config. Zero hardcoded domain content.
"""

from __future__ import annotations

from shared.models import Exchange, ExchangeRole, Project, Seed, Thread

ROLE_DESCRIPTIONS: dict[ExchangeRole, str] = {
    ExchangeRole.EXPLORER: (
        "Build on this conversation with bold mathematical creativity. Translate illuminating "
        "existential/geometric landmarks into exact algebraic, group-theoretic, or Clifford/lattice "
        "structures (explicit equations, rotors, invariants, or constructions) that can be tested "
        "computationally — never settling for vague metaphor or mere number-counting coincidences."
    ),
    ExchangeRole.CRITIC: (
        "Challenge the mathematical reasoning rigorously. Test candidate formulas on small explicit "
        "examples, edge cases, signs, and symmetries; distinguish what is genuinely [Derived] from "
        "what merely [Fits] weakly or is still [Not Met] by the model. Expose hidden coordinate or "
        "clock assumptions and find sharp counterexamples."
    ),
    ExchangeRole.SYNTHESIZER: (
        "Distill the surviving mathematical truth into self-contained, computationally testable "
        "propositions with exact equations and clear regime conditions, and identify the sharpest "
        "next mathematical rung needed to close any remaining [Not Met] gap."
    ),
}


def _format_criteria(project: Project) -> str:
    parts = []
    for c in project.evaluation_criteria:
        parts.append(f"- {c.name} (weight {c.weight}): {c.description}")
    return "\n".join(parts)


def _format_exchanges(exchanges: list[Exchange]) -> str:
    parts = []
    for ex in exchanges:
        parts.append(f"[{ex.role.value.upper()} — {ex.model}]:\n{ex.response}")
    return "\n\n".join(parts)


def build_exchange_prompt(
    project: Project,
    thread: Thread,
    exchanges: list[Exchange],
    role: ExchangeRole,
    seed: Seed,
) -> str:
    """Build prompt for one exploration exchange."""
    sections = [
        f"SYSTEM CONTEXT: {project.context}",
        f"RESEARCH GOAL: {project.goal}",
        f"EVALUATION CRITERIA:\n{_format_criteria(project)}",
        f"GUIDANCE: {project.exploration_guidance}",
        f"SEED BEING EXPLORED: {seed.text}",
    ]
    if exchanges:
        sections.append(f"CONVERSATION SO FAR:\n{_format_exchanges(exchanges)}")
    sections.append(f"YOUR ROLE: {ROLE_DESCRIPTIONS[role]}")
    sections.append("RESPOND:")
    return "\n\n".join(sections)


def build_extraction_prompt(
    project: Project,
    exchanges: list[Exchange],
) -> str:
    """Build prompt for extracting atomic insights from a thread."""
    return (
        "Given this research conversation, extract the atomic insights — claims "
        "that can be independently evaluated. For each insight, specify "
        "confidence (high/medium/low) and relevant tags.\n\n"
        f"PROJECT GOAL: {project.goal}\n\n"
        f"CONVERSATION:\n{_format_exchanges(exchanges)}\n\n"
        "Format each insight as:\n"
        "INSIGHT N: <concise, self-contained formal mathematical claim with LaTeX>\n"
        "LAYMAN: <1-2 plain-English sentences giving the everyday intuitive picture without dense jargon>\n"
        "SIGNIFICANCE: <1 sentence explaining why this matters for our overarching research goal>\n"
        "CONFIDENCE: high|medium|low\n"
        "TAGS: tag1, tag2, ..."
    )
