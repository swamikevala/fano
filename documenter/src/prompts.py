"""Prompt templates for the Documenter engine.

All LLM interaction prompts are centralized here for easy review and tuning.
"""

DEDUP_CHECK = """You are a research document assistant. Given an insight and existing
document sections, determine if the insight is already represented.

INSIGHT:
{insight_text}

EXISTING SECTIONS:
{sections_text}

Respond in JSON:
{{"is_duplicate": true/false, "prerequisites": ["concept_name", ...], "concepts": ["concept_name", ...]}}

- is_duplicate: true if the insight's core claim is already covered
- prerequisites: concept names this insight depends on that are NOT in existing sections
- concepts: new concept names this insight establishes
"""

PROOF_ROOM_MARKER = "---PROOF_ROOM---"

DRAFT_SECTION = """Write a Companion Guide section for a curious first-time reader.

RESEARCH GOAL: {goal}

INSIGHT: {insight_text}
SOURCE VERIFICATION: {verification}

CONTEXT (relevant existing sections):
{context}

Start with a short descriptive Markdown title. Connect the insight to the
surrounding narrative and define each term before using it. Include:
- Everyday Intuitive Anchor: start with a familiar situation.
- Concrete Worked Example: walk through one small case step by step.
- Visual ASCII/Mermaid Diagram: label the parts and explain how to read it.
- Where the Analogy Breaks: explain the limits of the example.
- Honest Verification Badge: state exactly what the source verification
  covers. Never treat model agreement, an analogy or a diagram as proof.

Keep the guide self-contained. If a formal argument is available, put it
after a line containing only ---PROOF_ROOM---. Give definitions, assumptions,
proof steps and limitations there. Do not invent evidence.
Respond with ONLY the section content.
"""

BLIND_READER = """Read this Companion Guide as a newcomer with no prior context.
Can you explain it using only the text below? Return JSON with "understood"
(boolean), "undefined_jargon" (array of strings) and "feedback" (string).

{guide}
"""

CLARIFY_GUIDE = """Revise this Companion Guide once for a first-time reader.
Define unfamiliar terms in plain language and address the reader's confusion.
Preserve the title, example, diagram, limitations and verification badge.
Return only the revised guide, without a proof appendix.

READER FEEDBACK: {feedback}

{guide}
"""

REVISE_SECTION = """You are a research document editor. Revise this section based
on the annotation.

RESEARCH GOAL: {goal}

CURRENT SECTION TITLE: {section_title}
CURRENT CONTENT:
{section_content}

ANNOTATION: {annotation_content}

CONTEXT (surrounding sections):
{context}

Produce a revised version of the section that addresses the annotation.
Preserve the Companion Guide and any ---PROOF_ROOM--- separation.
Respond with ONLY the revised content.
"""

REVIEW_SECTION = """You are a research document reviewer. Review this section for
quality and consistency.

RESEARCH GOAL: {goal}

SECTION TITLE: {section_title}
SECTION CONTENT:
{section_content}

CONTEXT (surrounding sections):
{context}

Does this section accurately represent the findings? Is it consistent with
the current document? Check the example, diagram, terminology and limits of
the evidence. Preserve the Companion Guide and any ---PROOF_ROOM--- separation.

If no changes needed, respond with "NO_CHANGES".
Otherwise, respond with the revised content.
"""

_REVIEW_INSTRUCTIONS = """
Score each criterion from 0.0 to 1.0.
{criteria}

Give a verdict of accept, reject or uncertain. Respond with one JSON object
containing "verdict", "scores" (criterion names mapped to numbers) and "reasoning".
"""

EVALUATE_DRAFT = """Evaluate whether the proposed draft accurately represents
the source insight and supports the research goal.

RESEARCH GOAL: {goal}

SOURCE INSIGHT:
{source}

PROPOSED DRAFT:
{proposal}
""" + _REVIEW_INSTRUCTIONS

EVALUATE_REVISION = """Evaluate whether the proposed revision addresses the
annotation while preserving accurate material from the original section.

RESEARCH GOAL: {goal}

ORIGINAL SECTION TITLE: {title}
ORIGINAL CONTENT:
{original}

ANNOTATION:
{source}

PROPOSED REVISION:
{proposal}
""" + _REVIEW_INSTRUCTIONS
