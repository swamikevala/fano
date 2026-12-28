"""Hybrid Living Research Wiki + Reading Spine projection over StateStore.

Projects Companion-Guide sections, Domain Hubs, Verified Theorems, Boundary
Obstructions, Blinded Resonance Cards, and Emerging Insights into a richly
cross-linked mathematical & contemplative wiki with dynamic [[Concept]] links,
incoming backlinks ("Referenced By"), explicit epistemic status badges, and
direct provenance links to /source/<source_id>.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from control.math_render import math_truncate
from shared.models import Finding, Insight, InsightStatus, Section, SectionStatus, Source, StateStoreInterface

_WIKI_LINK_RE = re.compile(r"\[\[([^\[\]|]+)(?:\|([^\[\]]+))?\]\]")


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return s[:72] or "entry"


@dataclass
class WikiArticle:
    slug: str
    title: str
    category: str  # "spine" | "hub" | "theorem" | "obstruction" | "resonance" | "insight"
    epistemic_badge: str  # "Verified Theorem" | "Boundary Obstruction" | "Blinded Resonance" | "Companion Chapter" | "Exploratory Synthesis" | "Domain Hub"
    badge_tone: str  # "teal" | "rose" | "gold" | "purple" | "blue"
    layman_summary: str
    significance: str
    guide_markdown: str
    proof_markdown: str = ""
    domain: str = "foundations"
    order_key: int = 100
    source_links: list[dict[str, str]] = field(default_factory=list)
    outgoing_slugs: list[str] = field(default_factory=list)
    backlinks: list[dict[str, str]] = field(default_factory=list)
    establishes: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)


DOMAIN_HUBS: tuple[dict[str, str], ...] = (
    {
        "slug": "hub-cl03-balanced-cube",
        "title": "Cl(0,3) Vertex-Balanced Cube & Hidden Reality Inside Zero",
        "domain": "cl03_balanced_cube_and_hidden_zero",
        "summary": "How the Cl(0,3) cube balanced on its vertex represents existence, and how the Clifford product uv = u·v + u∧v reveals the hidden bivector/pseudoscalar dimensions that accountancy mathematics collapses to zero.",
        "keywords": "cl(0,3),clifford,cube,vertex,bivector,rotor,pseudoscalar,zero,torsor,carry,balance",
    },
    {
        "slug": "hub-rotation-vs-tangent",
        "title": "Physical as Rotation vs. Non-Physical as Flying Off at a Tangent",
        "domain": "rotation_vs_tangent_and_recognition",
        "summary": "Axiomatizing the physical world as closed cyclic rotor rotation exp(θB) and the non-physical as unbounded tangential escape — together with how 1 and primes {2, 3, 5} close the physical while p ≥ 7 opens the non-physical.",
        "keywords": "rotation,tangent,physical,non-physical,smooth,2,3,5,prime,seven,icosahedral,escape",
    },
    {
        "slug": "hub-time-235-and-svara",
        "title": "Cyclic Time, Scriptural {2,3,5} Time Units & Svara Frequency Ratios",
        "domain": "primes_235_time_and_svara",
        "summary": "Why time is a rotation, why Vedic/yogic scriptures measure time exclusively in {2,3,5}-smooth units (truṭi, prāṇa, nāḍī, muhūrta, 108, 432000), and their isomorphism with 5-limit musical svara/śruti frequency ratios.",
        "keywords": "time,kala,muhurta,ghatika,truti,shruti,śruti,svara,comma,carnatic,melakarta,5-limit,ratio",
    },
    {
        "slug": "hub-consciousness-fano-recognition",
        "title": "How Consciousness Knows Itself: Pratyabhijñā & Fano PG(2,2)",
        "domain": "kashmiri_shaivism_pratyabhijna",
        "summary": "The mathematics of reflexive self-recognition (Knower–Knowing–Known / Pramātṛ–Pramāṇa–Prameya) in Kṣemarāja's Pratyabhijñā and how 3 distinctions generate 2^3 - 1 = 7 active states and PG(2,2).",
        "keywords": "fano,pg(2,2),consciousness,kshemaraja,kṣemarāja,pratyabhijna,pratyabhijñā,spanda,shaiv,recognition",
    },
    {
        "slug": "hub-energy-body-nadis-chakras",
        "title": "Human & Cosmic Energy Body: Chakras, Iḍā–Piṅgalā–Suṣumnā & 72,000 Nāḍīs",
        "domain": "subtle_energy_body_nadis_chakras",
        "summary": "Deriving subtle-body topology from Cl(0,3) vertex-axis symmetry, 7 active non-scalar blades / Fano incidences (chakras), triadic channel polarity, and the {2,3,5}-smooth branching 72,000 = 2^6 · 3^2 · 5^3.",
        "keywords": "nadi,nāḍī,chakra,sushumna,suṣumnā,ida,pingala,72000,energy,sadhguru,panini,pāṇini,lopa",
    },
    {
        "slug": "hub-addition-multiplication",
        "title": "Addition ↔ Multiplication, Triadic Carries & the Riemann Horizon",
        "domain": "addition_multiplication_and_riemann",
        "summary": "Testing our relational and Cl(0,3) axioms against hard number-theoretic touchstones: zero-sum triadic carries Φ_n(Q,R), prime detection, and balanced Gaussian representations N_bal(2m) = r_2(m) r_6(m).",
        "keywords": "triad,addition,multiplication,carry,discriminant,carmichael,witt,riemann,zeta,gaussian,n_bal",
    },
)


def extract_insight_layers(ins: Insight) -> tuple[str, str, str]:
    """Return (layman_summary, significance, formal_statement) for an Insight."""
    rec = ins.review_record if isinstance(ins.review_record, dict) else {}
    layman = str(rec.get("layman_summary") or "").strip()
    sig = str(rec.get("significance") or "").strip()
    formal = ins.text.strip()

    # Also support inline LAYMAN: / SIGNIFICANCE: markers if present in text
    if not layman and "LAYMAN:" in formal:
        m_lay = re.search(r"LAYMAN:\s*(.+?)(?:\nSIGNIFICANCE:|\nFORMAL:|\Z)", formal, re.DOTALL)
        m_sig = re.search(r"SIGNIFICANCE:\s*(.+?)(?:\nFORMAL:|\Z)", formal, re.DOTALL)
        m_for = re.search(r"FORMAL:\s*(.+)\Z", formal, re.DOTALL)
        if m_lay:
            layman = m_lay.group(1).strip()
        if m_sig:
            sig = m_sig.group(1).strip()
        if m_for:
            formal = m_for.group(1).strip()

    return layman, sig, formal


async def build_wiki_catalog(store: StateStoreInterface, project_id: str) -> dict[str, Any]:
    sections: list[Section] = await store.list_sections(project_id)
    insights: list[Insight] = await store.list_insights(project_id)
    findings: list[Finding] = await store.list_findings(project_id)
    sources: list[Source] = await store.list_sources(project_id)
    source_by_id = {s.id: s for s in sources}

    articles: dict[str, WikiArticle] = {}
    title_to_slug: dict[str, str] = {}

    def _register(art: WikiArticle) -> None:
        base = art.slug
        idx = 2
        while art.slug in articles:
            art.slug = f"{base}-{idx}"
            idx += 1
        articles[art.slug] = art
        title_to_slug[art.title.lower()] = art.slug
        for concept in art.establishes:
            title_to_slug[concept.lower()] = art.slug

    # 1. Reading Spine (Companion-Guide Sections)
    for sec in sorted(sections, key=lambda s: s.order_index):
        guide_md, _, proof_md = sec.content.partition("---PROOF_ROOM---")
        guide_md = guide_md.strip()
        proof_md = proof_md.strip()
        first_para = next(
            (p.strip() for p in guide_md.split("\n\n") if p.strip() and not p.strip().startswith("#")),
            guide_md[:280],
        )
        src_links: list[dict[str, str]] = []
        if sec.source_insight_id:
            for f in findings:
                if f.related_insight_id == sec.source_insight_id and f.source_id in source_by_id:
                    so = source_by_id[f.source_id]
                    src_links.append({"id": so.id, "title": so.title or so.url, "url": so.url})
        badge = "Verified Chapter" if sec.status == SectionStatus.STABLE else "Companion Chapter"
        _register(WikiArticle(
            slug=f"ch-{sec.order_index + 1}-{slugify(sec.title)}",
            title=sec.title,
            category="spine",
            epistemic_badge=badge,
            badge_tone="teal" if sec.status == SectionStatus.STABLE else "gold",
            layman_summary=first_para,
            significance=f"Part #{sec.order_index + 1} of the Guided Companion Spine.",
            guide_markdown=guide_md,
            proof_markdown=proof_md,
            domain=(sec.establishes[0] if sec.establishes else "foundations"),
            order_key=sec.order_index,
            source_links=src_links,
            establishes=list(sec.establishes),
            requires=list(sec.requires),
        ))

    # 2. Established Theorems, Boundary Obstructions & Contemplative Resonance Cards
    for f in findings:
        src = source_by_id.get(f.source_id or "")
        if src and src.domain == "private_local":
            continue
        raw_title = (src.title if src and src.title else (f.summary.splitlines()[0][:90] if f.summary else "Research Entry"))
        clean_title = re.sub(r"^\[(?:Established Theorem|Verified Obstruction|Resonance Card|Sadhguru Truth)\]\s*", "", raw_title).strip()
        src_link = [{"id": src.id, "title": src.title or src.url, "url": src.url}] if src else []

        if f.finding_type == "sadhguru_truth":
            sg_body = math_truncate(f.summary.strip(), 4500)
            first_line = f.summary.splitlines()[0].replace("**Verbatim Sadhguru Gem:**", "").strip()
            _register(WikiArticle(
                slug=f"sg-{slugify(clean_title)}",
                title=clean_title,
                category="sadhguru_truth",
                epistemic_badge="✦ Sadhguru Truth · Illuminating Gem",
                badge_tone="gold",
                layman_summary=math_truncate(first_line, 420),
                significance="Axiomatic existential landmark from the 130+ page Sadhguru Excerpts corpus (sg-maths-excerpts.odt) — not debated; our mathematical models validate themselves against this structure.",
                guide_markdown=f"### Illuminating Statement & Mathematical Model Lens\n\n{sg_body}",
                proof_markdown="",
                domain="sadhguru_truths",
                order_key=150,
                source_links=src_link,
            ))
        elif f.finding_type in ("established_theorem", "theorem"):
            plain, _, formal = f.summary.partition("\n\nFormal:")
            plain_clean = math_truncate(plain.strip(), 3500)
            formal_clean = math_truncate((formal.strip() or f.summary.strip()), 5000)
            _register(WikiArticle(
                slug=f"thm-{slugify(clean_title)}",
                title=clean_title,
                category="theorem",
                epistemic_badge="Verified Theorem",
                badge_tone="teal",
                layman_summary=math_truncate(plain.strip(), 420),
                significance="Established mathematical foundation from the verified Balanced Cube & Recognition corpus.",
                guide_markdown=f"### Intuitive Picture\n\n{plain_clean}",
                proof_markdown=formal_clean,
                domain=f.domain or "mathematics",
                order_key=200,
                source_links=src_link,
            ))
        elif f.finding_type == "obstruction":
            obs_body = math_truncate(f.summary.strip(), 4000)
            _register(WikiArticle(
                slug=f"obs-{slugify(clean_title)}",
                title=clean_title,
                category="obstruction",
                epistemic_badge="Boundary Obstruction",
                badge_tone="rose",
                layman_summary=math_truncate(f.summary.strip(), 420),
                significance="Permanent counterexample / impossibility wall preventing wasted exploration down false paths.",
                guide_markdown=f"### What Fails and Why (Boundary Wall)\n\n{obs_body}",
                proof_markdown="",
                domain="obstruction",
                order_key=300,
                source_links=src_link,
            ))
        elif f.finding_type == "resonance_card":
            res_body = math_truncate(f.summary.strip(), 4000)
            _register(WikiArticle(
                slug=f"res-{slugify(clean_title)}",
                title=clean_title,
                category="resonance",
                epistemic_badge="Blinded Contemplative Resonance",
                badge_tone="purple",
                layman_summary=math_truncate(f.summary.splitlines()[0].replace("Skeleton:", "").strip(), 420),
                significance="Cross-domain structural motif tested via authority-stripped adversarial refutation (heuristic bridge, not a proof by analogy).",
                guide_markdown=f"### Structural Motif & Kill Condition\n\n{res_body}",
                proof_markdown="",
                domain="contemplative_resonance",
                order_key=400,
                source_links=src_link,
            ))

    # 3. Emerging & Verified Live Insights
    for ins in sorted(insights, key=lambda x: x.created_at, reverse=True)[:35]:
        if ins.status == InsightStatus.DISCARDED:
            continue
        layman, sig, formal = extract_insight_layers(ins)
        short_title = (layman or formal).split(".")[0][:88].strip()
        if len(short_title) < 12:
            short_title = f"Insight {ins.id[:8]}"
        verified = ins.status in (InsightStatus.ATTESTED, InsightStatus.INCORPORATED)
        badge = "Verified Insight" if verified else ("Refuted / Disputed" if ins.status == InsightStatus.DISPUTED else "Exploratory Synthesis")
        tone = "teal" if verified else ("rose" if ins.status == InsightStatus.DISPUTED else "blue")
        rel_sources = [
            {"id": source_by_id[f.source_id].id, "title": source_by_id[f.source_id].title or source_by_id[f.source_id].url, "url": source_by_id[f.source_id].url}
            for f in findings
            if f.related_insight_id == ins.id and f.source_id in source_by_id
        ]
        guide_parts = []
        if layman:
            guide_parts.append(f"### In Plain Words\n\n{layman}")
        if sig:
            guide_parts.append(f"### Why It Matters\n\n{sig}")
        if not guide_parts:
            guide_parts.append("### Mathematical Claim\n\n" + formal)
        _register(WikiArticle(
            slug=f"ins-{ins.id[:10].lower()}",
            title=short_title,
            category="insight",
            epistemic_badge=badge,
            badge_tone=tone,
            layman_summary=layman or formal[:240],
            significance=sig or "Live discovery extracted from multi-model exploration.",
            guide_markdown="\n\n".join(guide_parts),
            proof_markdown=f"### Formal Mathematical Statement\n\n{formal}",
            domain=(ins.tags[0] if ins.tags else "mathematics"),
            order_key=250 if verified else 500,
            source_links=rel_sources,
        ))

    # 4. Build Domain Hubs dynamically linking all matching articles!
    existing_list = list(articles.values())
    active_hubs = list(DOMAIN_HUBS)
    if project_id != "fano-mathematics":
        proj = await store.get_project(project_id)
        if proj and proj.research_domains:
            active_hubs = [
                {
                    "slug": f"hub-{slugify(rd.name)}",
                    "title": rd.name.replace("_", " ").title(),
                    "domain": rd.name,
                    "summary": f"Thematic research hub for {rd.name.replace('_', ' ')} ({', '.join(rd.keywords[:6])}).",
                    "keywords": ",".join(rd.keywords) if rd.keywords else rd.name.replace("_", ","),
                }
                for rd in proj.research_domains
            ]
        elif proj:
            active_hubs = [
                {
                    "slug": f"hub-{slugify(proj.name)}",
                    "title": f"{proj.name} — Core Synthesis Hub",
                    "domain": "core",
                    "summary": proj.goal[:360],
                    "keywords": ",".join(re.findall(r"[a-zA-Z]{5,}", proj.goal.lower())[:10]),
                }
            ]

    for idx, hub in enumerate(active_hubs):
        kws = [k.strip().lower() for k in hub["keywords"].split(",") if k.strip()]
        matching = [
            a for a in existing_list
            if a.domain == hub["domain"]
            or any(k in (a.title.lower() + " " + a.layman_summary.lower() + " " + a.guide_markdown.lower()) for k in kws)
        ]
        lines = [f"### Domain Overview\n\n{hub['summary']}\n\n### Connected Wiki Pages ({len(matching)})"]
        for m in sorted(matching, key=lambda x: x.order_key)[:30]:
            lines.append(f"- **[[{m.slug}|{m.title}]]** — *{m.epistemic_badge}*: {m.layman_summary[:180]}")
        _register(WikiArticle(
            slug=hub["slug"],
            title=hub["title"],
            category="hub",
            epistemic_badge="Domain Hub",
            badge_tone="gold",
            layman_summary=hub["summary"],
            significance="Cross-referenced topical hub organizing theorems, obstructions, and resonances.",
            guide_markdown="\n".join(lines),
            domain=hub["domain"],
            order_key=10 + idx,
        ))

    # 5. Resolve [[target]] outgoing links and populate incoming backlinks ("Referenced By")
    for art in articles.values():
        combined = art.guide_markdown + "\n" + art.proof_markdown
        seen_out: list[str] = []
        for m in _WIKI_LINK_RE.finditer(combined):
            target_raw = m.group(1).strip()
            target_slug = (
                target_raw if target_raw in articles
                else title_to_slug.get(target_raw.lower())
                or (slugify(target_raw) if slugify(target_raw) in articles else None)
            )
            if target_slug and target_slug != art.slug and target_slug not in seen_out:
                seen_out.append(target_slug)
        art.outgoing_slugs = seen_out
        for dst_slug in seen_out:
            articles[dst_slug].backlinks.append({
                "slug": art.slug,
                "title": art.title,
                "badge": art.epistemic_badge,
            })

    return {
        "articles": articles,
        "title_to_slug": title_to_slug,
        "spine": [a for a in sorted(articles.values(), key=lambda x: x.order_key) if a.category == "spine"],
        "hubs": [a for a in sorted(articles.values(), key=lambda x: x.order_key) if a.category == "hub"],
        "sadhguru_truths": [a for a in articles.values() if a.category == "sadhguru_truth"],
        "theorems": [a for a in articles.values() if a.category == "theorem"],
        "obstructions": [a for a in articles.values() if a.category == "obstruction"],
        "resonances": [a for a in articles.values() if a.category == "resonance"],
        "insights": [a for a in articles.values() if a.category == "insight"],
    }
