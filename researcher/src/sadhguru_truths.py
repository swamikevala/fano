"""Sadhguru Truths — 130+ Page Excerpt Chunker, Illuminating Gems & Model-Validation Retriever.

Implements Swami's epistemological rule (from Sadhguru-Statements-as-Constraints.md):
- Sadhguru's statements in `sg-maths-excerpts.odt` are NOT debated or put on trial;
  they are treated as illuminating ground-truth existential landmarks ("Sadhguru Truths").
- Sanskrit scriptures (Tantraloka, Pratyabhijnahrdayam, Siva Sutras, Panini) cross-illuminate them.
- What IS tested and debated by the multi-model panel is whether OUR MATHEMATICAL MODEL
  genuinely derives and satisfies the stated geometric structure (rather than mere count-matching).
"""

from __future__ import annotations

import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from shared.models import (
    Confidence,
    Finding,
    Seed,
    SeedStatus,
    SeedType,
    Source,
    SourceChunk,
    StateStoreInterface,
    content_hash,
    generate_id,
)

# 18 Canonical Illuminating Gems distilled verbatim from sg-maths-excerpts.odt (130+ pages)
CANONICAL_SADHGURU_TRUTHS: tuple[dict[str, str], ...] = (
    {
        "id": "sg-truth-01-geometry-not-numbers",
        "title": "Geometry Is Existential Structure; Numbers Are Only a Product of Process",
        "quote": (
            "\"Mysticism and geometry are essentially one. ... But in mysticism there is no numbers. "
            "It's a conscious rejection of numbers, because numbers are a product of process. "
            "Geometry is an existential structure. ... The whole existence can be represented in the form of geometry.\""
        ),
        "illumination": (
            "A matching integer count alone is never sufficient mathematical validation; our axioms must derive "
            "intrinsic geometric incidence, symmetry, and relational invariance prior to coordinate counting."
        ),
        "keywords": "geometry numbers mysticism structure axioms coordinates counting",
    },
    {
        "id": "sg-truth-02-first-number-is-three",
        "title": "The First Manifest Number Is Three — It Never Happened as One",
        "quote": (
            "\"The first number is three ... it never happened as one.\" "
            "\"So three, five, seven has something to do with this dimension; it also has something to do with "
            "your breathing, the chakras in your system, and the cosmic geometry.\""
        ),
        "illumination": (
            "A single isolated reference has no relational manifestation; the first irreducible relational cell "
            "requires a triad (3 axes / 3 classes of ends / Knower-Knowing-Known), opening the odd activation ladder 3 -> 5 -> 7."
        ),
        "keywords": "three first number triad fano 3 5 7 odd distinction manifestation",
    },
    {
        "id": "sg-truth-03-still-core-dark-fringe-light",
        "title": "Still Non-Physical Core, Dark Transitional Fringe, and Physical Periphery",
        "quote": (
            "\"It has a core nature which is absolutely non-physical and it has a fringe nature which is dark, "
            "and it's a transition from non-physical to physical. ... The core is not a geographical position. "
            "It is in every subatomic particle, there is a core, which is nothingness. Somethingness is the periphery. "
            "... Mathematics will not go into the still core, [it enters] this dark space which is a transition from non-being to being.\""
        ),
        "illumination": (
            "Mathematics models the transitional dark phase space and observable boundary between ubiquitous "
            "non-local stillness (reference B=1 / hidden kernel) and manifest circular physicality (boundary B=0), "
            "never confusing algebraic 0 with the absolute core."
        ),
        "keywords": "core still dark fringe transition non-physical physical periphery zero nothingness",
    },
    {
        "id": "sg-truth-04-triangle-circle-ellipsoid-spiral",
        "title": "Triangle as First Energy Form; Circle -> Ellipsoid -> Spiral Physical Manifestation",
        "quote": (
            "\"When energy takes forms even in the limitless space ... the triangle is the basic form. "
            "When physical form happens, the first form is a linga. ... When the physical form manifests it is always circular. "
            "When it gains a certain momentum, it becomes an ellipsoid. Because of a mild dissymmetry ... it throws itself out to become a spiral.\""
        ),
        "illumination": (
            "Our Cl(0,3) / octahedral cell dynamics must exhibit: triangular energy faces tiling limitless reflection walls, "
            "circular phase orbits at centred zero-momentum balance, elliptical orbits of axis ratio exp(2*tau_0) under boost/momentum, "
            "and helical screw/spiral escape under mild dissymmetry."
        ),
        "keywords": "triangle linga circle circular ellipsoid ellipse spiral momentum dissymmetry rotation",
    },
    {
        "id": "sg-truth-05-opposite-spins-ida-pingala",
        "title": "Two Opposite Spins (Shiva-Shakti / Ida-Pingala) Hold Physicality Together",
        "quote": (
            "\"One is spinning clockwise, another is spinning anticlockwise. All the creation that you know as physical reality "
            "happens between these two. If this spin is lost, there is no creation as such. This is what is referred to as "
            "Shiva and Shakti, or within the body as Ida and Pingala. Ida spins anticlockwise and Pingala spins clockwise. "
            "If you reverse this with one, the other will naturally get reversed. If you hold one intact and reverse the spin of the other, "
            "the body will dematerialize itself — from existence to nonexistence.\""
        ),
        "illumination": (
            "Physical persistence requires a paired counter-rotating rotor/spinor invariant (e.g. e^{-i*theta} vs e^{+i*theta}); "
            "global conjugation reverses both while preserving the invariant, whereas forcing co-rotation collapses the path "
            "invariant Delta -> 0 within a quarter-turn."
        ),
        "keywords": "spin clockwise anticlockwise ida pingala shiva shakti rotor bivector cl(0,3) dematerialize",
    },
    {
        "id": "sg-truth-06-centrifugal-tangent-release",
        "title": "Physicality Is Cyclical Rotation; Riding the Centrifugal Releases into a Non-Physical Tangent",
        "quote": (
            "\"Fundamentally, we see physicality as a consequence of cyclical movement. ... Any cycle naturally has a "
            "centripetal force and a centrifugal force. If you ride the centrifugal, then you're released, a tangent is formed.\""
        ),
        "illumination": (
            "Validates the core North-Star axiom: physical existence is closed compact rotation (cyclical return), "
            "while liberation into the non-physical is tangential escape at the parabolic boundary between closed elliptic rotors and open trajectories."
        ),
        "keywords": "cycle cyclical rotation centripetal centrifugal tangent non-physical physical escape",
    },
    {
        "id": "sg-truth-07-breath-of-kala-and-time-births-space",
        "title": "Breath of Kala: Reverberation -> Ripples -> Cyclical Time, and Time Giving Birth to Space",
        "quote": (
            "\"When he exhaled, it's not that he has nostrils, he exhales from everywhere. ... This firmament of nothingness "
            "started reverberating initially, then caused ripples, those ripples led to cyclical movements.\" "
            "\"Time has given birth to space\" — cyclical Kala unfolding into spatial extension, distinct from non-cyclical Mahakala."
        ),
        "illumination": (
            "Rather than assuming 3D space + 1D external clock upfront, spatial extension and distance must emerge "
            "from intrinsic phase/rotational cycles (Kala) against non-successive stillness (Mahakala)."
        ),
        "keywords": "time kala mahakala space breath reverberation ripples cyclical clock svara",
    },
    {
        "id": "sg-truth-08-play-of-one-and-zero-sink-into-zero",
        "title": "Sinking Into Zero Without Disappearing — Hidden Fullness Beyond Accountancy Zero",
        "quote": (
            "\"The only play of the whole mathematics is between one and zero.\" "
            "Particles/states \"sink into zero\" — invisible to physical coordinate measurement yet retaining complete "
            "internal structure before re-manifesting."
        ),
        "illumination": (
            "In Cl(0,3), states whose visible scalar/linear display vanishes ('sinking into zero') retain full unit "
            "norm g=1 and bivector/pseudoscalar structure under the Clifford product ZZ^dagger."
        ),
        "keywords": "zero one sink hidden observable cl(0,3) clifford product balance sunya purna",
    },
    {
        "id": "sg-truth-09-seven-dimensions-112-chakras",
        "title": "Seven Dimensions Organizing 112 Counterpoint Chakras (7 x 16) & the Two-Triangle Star",
        "quote": (
            "\"There is no such thing as seven chakras. There are seven dimensions and these 112 chakras arrange themselves "
            "in these seven dimensions [7 x 16].\" \"Muladhara is the base of a downward pointing triangle; Sahasrar is the peak "
            "of the upward pointing triangle; Anahata is in the center. Two triangles have bred six equilateral triangles. "
            "Draw a single spiraling snake line from Muladhara -> Swadhishthana -> Manipuraka -> Anahata -> Vishuddhi -> Agna -> Sahasrar.\""
        ),
        "illumination": (
            "Viewed along the Cl(0,3) cube's vertex body-diagonal, top and bottom faces form two counter-oriented triangles "
            "(6 outer corners paired across Anahata at the centre = 7 dimensions), while the 112 D8/Clifford roots partition "
            "naturally into 7 classes of 16."
        ),
        "keywords": "seven dimensions 112 sixteen chakras triangle muladhara anahata sahasrar vertex cube d8",
    },
    {
        "id": "sg-truth-10-114th-single-loop-figure-eight",
        "title": "112 Counter-Cycle Chakras + 113th Semi-Physical + 114th Single-Loop Figure-of-Eight",
        "quote": (
            "\"This is the way all the 112 chakras are functioning: there's always a counterpoint, one going this way, "
            "one going that way. ... Two are outside the physical body. This 114th chakra is a manifestation which is not "
            "this kind of counter cycles. It is a loop by itself [a figure-of-eight infinity loop, 8-11 inches above the head]. "
            "That is the last step of physicality.\""
        ),
        "illumination": (
            "Contrasts generic paired counter-cycles (C vs C^{-1}) with a self-dual figure-of-eight circuit crossing the "
            "central reference whose half-turn exchanges its two lobes (an involution-fixed single loop at the boundary of physicality)."
        ),
        "keywords": "114 112 figure eight single loop counterpoint chakra dvadasanta boundary",
    },
    {
        "id": "sg-truth-11-72000-nadis-21-and-51",
        "title": "72,000 Nadis (36,000 Ida + 36,000 Pingala) Meeting at 114 Junctions, and the 21 / 51 Split",
        "quote": (
            "\"In the energy body, in the Pranamaya Kosha, there are 72,000 nadis — 36,000 branching left (Ida), "
            "36,000 branching right (Pingala). A nadi is not a physical nerve; it is a pathway of prana movement, "
            "meeting significantly at 114 junction points.\" Of the 72 modular pathways/scales: 21 suffice for full physical life, "
            "while the remaining 51 open non-physical dimensions."
        ),
        "illumination": (
            "72,000 = 2^6 * 3^2 * 5^3 and 36,000 = 2^5 * 3^2 * 5^3 are pure {2,3,5}-smooth harmonic branching lattices "
            "(matching the 72 = 2^3 * 3^2 Melakarta svara framework), while 114 = 2 * 3 * 19 and 21 = 3 * 7 introduce primes >= 7."
        ),
        "keywords": "72000 36000 nadis prana 114 72 21 51 melakarta 2 3 5 smooth energy body",
    },
    {
        "id": "sg-truth-12-84-creations-21-footprints",
        "title": "84 Cycles of Creation with 21 Legible Footprints (Retained Residue Memory)",
        "quote": (
            "84 creations have occurred so far toward 112 in all (113th semi-physical, 114th non-physical and lasting). "
            "Of the 84 cycles, 21 leave a legible 'footprint' in our system (10 almost non-physical, 11 physical, the last 4 strongly physical) — "
            "the basis for building 'a mathematical ladder from the footprint.'"
        ),
        "illumination": (
            "Demands an iterative emission-and-dissolution operator where each cycle leaves an algebraic carry/holonomy "
            "residue ('footprint') rather than resetting to memoryless accountancy zero."
        ),
        "keywords": "84 creations 21 footprint memory residue ladder carry return cycles",
    },
    {
        "id": "sg-truth-13-many-centres-brushstroke",
        "title": "Many Non-Subordinate Centres Expanding & Thinning Outward Like a Brushstroke",
        "quote": (
            "Creation springs around many emitted centres — \"Not sub-universes\" — each a full force of its own. "
            "\"In the core, everything is moving out, not moving in. If they go a certain distance from this core, they dissolve\" — "
            "like a brushstroke starting thick and thinning out."
        ),
        "illumination": (
            "Every reference cell in the hyperbolic/octahedral tiling is isometric and non-subordinate (transitive half-step "
            "action), while apparent angular measure from any chosen reference decays exponentially exp(-2d) with step depth."
        ),
        "keywords": "centres tiling cells outward dissolve brushstroke hyperbolic symmetry",
    },
    {
        "id": "sg-truth-14-odd-activating-even-balancing",
        "title": "Odd Numbers (3, 5, 7) for Activation; Even Numbers for Balancing & Stabilization",
        "quote": (
            "\"If it is for activating we are using odd numbers [3, 5, 7]. If it is for balancing we will use even numbers.\""
        ),
        "illumination": (
            "An odd number of half-steps / reflections flips dual tetrahedra in the balanced cube (changing polarity and "
            "driving active transition), whereas an even number restores orientation and stabilizes balance."
        ),
        "keywords": "odd even activating balancing parity 3 5 7 tetrahedra reflection cube",
    },
    {
        "id": "sg-truth-15-solar-human-time-harmonics",
        "title": "Solar-Physiological Time Cycles (8.5, 12, 24, 33, 42, 60, 84, 108, 432000) & Cosmic Alignment",
        "quote": (
            "\"Yoga is about aligning your system to the cosmic geometry. The first and most intimate piece of cosmos for us "
            "is the solar system.\" Human geometry locks onto solar cycles (~12 and 24 years + 8.5 childhood phase -> age 33 upsurge, "
            "42, 60 completion of 5 solar cycles, 84, and breath/kala ratios 108, 21,600 breaths/day)."
        ),
        "illumination": (
            "Links biological/pranic periodicity directly to {2,3,5}-smooth celestial and svara harmonic ratios "
            "(12 = 2^2*3, 24 = 2^3*3, 60 = 2^2*3*5, 108 = 2^2*3^3, 21600 = 2^5*3^3*5^2), punctuated by 7-multiples (42, 84) at major transitions."
        ),
        "keywords": "solar cycle time 33 42 60 84 108 21600 breath cosmic geometry 2 3 5",
    },
    {
        "id": "sg-truth-16-equilateral-triangles-in-circle",
        "title": "Equilateral Triangle Within a Circle with Central Dot, Breeding Infinite Triangles",
        "quote": (
            "\"An equilateral triangle within a circle with a dot in the centre. ... You can start with two equilateral triangles "
            "and make this grow into trillions of triangles — if you get it right, you will only generate more equilateral triangles.\""
        ),
        "illumination": (
            "Exact Klein-disk picture of one reflection wall of the balanced cell: an ideal equilateral triangle inscribed "
            "in the boundary circle (B=0), pierced at its centre by the still reference axis, generating an infinite Coxeter triangle tiling by reflection."
        ),
        "keywords": "equilateral triangle circle dot reflection tiling klein boundary coxeter",
    },
)

SADHGURU_FRONTIER_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "type": "question",
        "priority": 10,
        "tags": ["sadhguru_truth", "112_chakras", "cl03", "d8_roots"],
        "text": "Sadhguru Truth Validation (7 Dimensions x 16 = 112 Counterpoint Chakras & Two-Triangle Star): Show how the 112 D8 / Clifford root pairs attach canonically as 7 classes of 16 to the 6 corners (two counter-oriented triangular faces along the vertex diagonal) plus the central Anahata reference of the Cl(0,3) balanced cube.",
    },
    {
        "type": "question",
        "priority": 10,
        "tags": ["sadhguru_truth", "114th_chakra", "figure_eight", "single_loop"],
        "text": "Sadhguru Truth Validation (114th Single-Loop Figure-of-Eight vs. 112 Counter-Cycles): Classify closed rotor/cell circuits in Cl(0,3) to prove how a unique involution-fixed figure-of-eight single loop emerges beyond the 112 paired clockwise/anticlockwise counter-cycles as the final boundary of physicality.",
    },
    {
        "type": "question",
        "priority": 10,
        "tags": ["sadhguru_truth", "ida_pingala", "opposite_spins", "chirality"],
        "text": "Sadhguru Truth Validation (Ida Anticlockwise & Pingala Clockwise Opposite Spins): Using the Cl(0,3) pseudoscalar I = e_1 e_2 e_3 and vertex body-diagonal orientation, derive the left/right chirality invariant distinguishing Ida (anticlockwise) and Pingala (clockwise) counter-rotations, verifying why reversing one reverses both while forcing co-rotation collapses physicality.",
    },
    {
        "type": "question",
        "priority": 10,
        "tags": ["sadhguru_truth", "time_births_space", "kala", "primes_235"],
        "text": "Sadhguru Truth Validation ('Time Has Given Birth to Space' & {2,3,5} Kala/Svara Cycles): Derive 3D spatial separation and metric geometry as emergent invariants of coupled Cl(0,3) rotational phase clocks (cyclical Kala vs. non-cyclical Mahakala), explaining why physical time units and svara lattices factor into {2,3,5} while 72,000 = 2^6*3^2*5^3 nadis meet at 114 junctions.",
    },
    {
        "type": "question",
        "priority": 10,
        "tags": ["sadhguru_truth", "84_creations", "21_footprints", "residue_memory"],
        "text": "Sadhguru Truth Validation ('Mathematical Ladder from the Footprint' — 84 Cycles & 21 Legible Residues): Formulate an iterative expansion-and-dissolution map into structured zero in Cl(0,3) that retains cumulative holonomy footprints across cycles rather than resetting to accountancy zero, testing whether finite grade/modular filtration bounds legible footprints.",
    },
)


def extract_odt_paragraphs(odt_path: Path) -> list[str]:
    """Read all non-empty paragraphs from an OpenDocument Text (.odt) archive read-only."""
    with zipfile.ZipFile(odt_path, "r") as zf:
        root = ET.fromstring(zf.read("content.xml"))
    paras: list[str] = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag in ("p", "h"):
            txt = " ".join("".join(el.itertext()).replace("\xa0", " ").split()).strip()
            if txt:
                paras.append(txt)
    return paras


def chunk_paragraphs(paras: list[str], target_chars: int = 2400) -> list[tuple[str, str]]:
    """Group paragraphs into ~115 readable, FTS5-searchable segments with approximate page locators."""
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0
    cum_chars = 0
    for p in paras:
        if re.match(r"^[-_=*]{3,}$", p) and buf_len >= 600:
            approx_page = max(1, int(round((cum_chars - buf_len / 2) / 2200)) + 1)
            chunks.append((f"sg-maths-excerpts.odt#page~{approx_page}", "\n\n".join(buf)))
            buf, buf_len = [], 0
            continue
        buf.append(p)
        buf_len += len(p) + 2
        cum_chars += len(p) + 2
        if buf_len >= target_chars:
            approx_page = max(1, int(round((cum_chars - buf_len / 2) / 2200)) + 1)
            chunks.append((f"sg-maths-excerpts.odt#page~{approx_page}", "\n\n".join(buf)))
            buf, buf_len = [], 0
    if buf:
        approx_page = max(1, int(round((cum_chars - buf_len / 2) / 2200)) + 1)
        chunks.append((f"sg-maths-excerpts.odt#page~{approx_page}", "\n\n".join(buf)))
    return chunks


async def ingest_sadhguru_truths_corpus(
    store: StateStoreInterface,
    project_id: str = "fano-mathematics",
    odt_path: Path = Path("/home/swami/balanced-cube/sg-maths-excerpts.odt"),
    notes_paths: tuple[Path, ...] = (
        Path("/home/swami/balanced-cube/nov-2026/Sadhguru-Statements-as-Constraints.md"),
        Path("/home/swami/balanced-cube/Sadhguru-Cl3-Research-Note.md"),
    ),
) -> dict[str, int]:
    """Idempotently ingest 130+ pages of sg-maths-excerpts.odt into FTS5 chunks, 16 canonical Sadhguru Truth gems, and 5 P10 validation seeds."""
    now = datetime.now(timezone.utc)
    counts = {"odt_chunks": 0, "note_chunks": 0, "truth_gems": 0, "seeds_added": 0}

    # 1. Master ODT Source + FTS5 SourceChunks (all 130+ pages searchable!)
    if odt_path.is_file():
        paras = extract_odt_paragraphs(odt_path)
        chunks = chunk_paragraphs(paras, target_chars=2400)
        odt_url = f"file://{odt_path}#sadhguru-truths-corpus"
        src = await store.get_source_by_url(odt_url, project_id)
        if src is None:
            src = Source(
                id=generate_id(),
                project_id=project_id,
                url=odt_url,
                domain="sadhguru_truths",
                title="[Sadhguru Truths Master Corpus] sg-maths-excerpts.odt (130+ Pages Verbatim Excerpts)",
                trust_score=100,
                trust_tier="authoritative",
                content_hash=content_hash("\n".join(paras[:50])),
                evaluated_at=now,
                created_at=now,
            )
            await store.create_source(src)

        if hasattr(store, "list_source_chunks") and hasattr(store, "create_source_chunk"):
            existing_chunks = await store.list_source_chunks(project_id, source_id=src.id)
            if len(existing_chunks) < len(chunks):
                existing_ids = {c.id for c in existing_chunks}
                for idx, (loc, txt) in enumerate(chunks):
                    cid = f"{src.id}:sgchunk:{idx}"
                    if cid not in existing_ids:
                        await store.create_source_chunk(SourceChunk(
                            id=cid,
                            source_id=src.id,
                            project_id=project_id,
                            chunk_index=idx,
                            locator=loc,
                            text=txt,
                            sha256=content_hash(txt),
                            created_at=now,
                        ))
                        counts["odt_chunks"] += 1

    # 2. Companion synthesis notes into FTS5 chunks
    for np in notes_paths:
        if np.is_file() and hasattr(store, "create_source_chunk") and hasattr(store, "list_source_chunks"):
            n_url = f"file://{np}#sadhguru-constraint-analysis"
            nsrc = await store.get_source_by_url(n_url, project_id)
            raw_md = np.read_text(encoding="utf-8", errors="replace")
            if nsrc is None:
                nsrc = Source(
                    id=generate_id(),
                    project_id=project_id,
                    url=n_url,
                    domain="sadhguru_truths",
                    title=f"[Sadhguru Constraint Note] {np.name}",
                    trust_score=98,
                    trust_tier="authoritative",
                    content_hash=content_hash(raw_md[:4000]),
                    evaluated_at=now,
                    created_at=now,
                )
                await store.create_source(nsrc)
            ex_nc = await store.list_source_chunks(project_id, source_id=nsrc.id)
            if not ex_nc:
                n_paras = [p.strip() for p in raw_md.split("\n\n") if p.strip()]
                for idx, (loc, txt) in enumerate(chunk_paragraphs(n_paras, target_chars=2600)):
                    await store.create_source_chunk(SourceChunk(
                        id=f"{nsrc.id}:notechunk:{idx}",
                        source_id=nsrc.id,
                        project_id=project_id,
                        chunk_index=idx,
                        locator=f"{np.name}#sec~{idx + 1}",
                        text=txt,
                        sha256=content_hash(txt),
                        created_at=now,
                    ))
                    counts["note_chunks"] += 1

    # 3. 16 Canonical Sadhguru Truth Illuminating Gems (Finding.finding_type = "sadhguru_truth")
    existing_urls = {s.url for s in await store.list_sources(project_id)}
    for gem in CANONICAL_SADHGURU_TRUTHS:
        g_url = f"sadhguru-truth://{gem['id']}"
        if g_url in existing_urls:
            continue
        existing_urls.add(g_url)
        g_src = Source(
            id=generate_id(),
            project_id=project_id,
            url=g_url,
            domain="sadhguru_truths",
            title=f"[Sadhguru Truth] {gem['title']}",
            trust_score=100,
            trust_tier="authoritative",
            content_hash=content_hash(gem["quote"]),
            evaluated_at=now,
            created_at=now,
        )
        await store.create_source(g_src)
        summary = (
            f"**Verbatim Sadhguru Gem:** {gem['quote']}\n\n"
            f"**Mathematical Illumination & Model Constraint:** {gem['illumination']}"
        )
        await store.create_finding(Finding(
            id=generate_id(),
            project_id=project_id,
            source_id=g_src.id,
            finding_type="sadhguru_truth",
            summary=summary,
            confidence=1.0,
            domain="sadhguru_truths",
            related_insight_id=None,
            created_at=now,
        ))
        counts["truth_gems"] += 1

    # 4. Plant 5 Priority-10 Model-Validation Frontier Seeds
    seen_seeds = {content_hash(s.text) for s in await store.list_seeds(project_id)}
    for sd in SADHGURU_FRONTIER_SEEDS:
        h = content_hash(sd["text"])
        if h in seen_seeds:
            continue
        seen_seeds.add(h)
        await store.create_seed(Seed(
            id=generate_id(),
            project_id=project_id,
            text=sd["text"],
            type=SeedType(sd["type"]),
            priority=int(sd["priority"]),
            tags=list(sd["tags"]),
            confidence=Confidence.HIGH,
            source="sadhguru_truths_corpus",
            notes="Model-validation seed anchored in sg-maths-excerpts.odt",
            status=SeedStatus.ACTIVE,
            parent_seed_id=None,
            modification_reason=None,
            exploration_count=0,
            created_at=now,
            updated_at=now,
        ))
        counts["seeds_added"] += 1

    return counts


_STOPWORDS = {
    "about", "across", "after", "against", "among", "around", "because", "between",
    "could", "derive", "determine", "discover", "explain", "explore", "formalize",
    "foundational", "framework", "given", "identify", "investigate", "mathematical",
    "mathematics", "model", "prove", "question", "relational", "structure", "their",
    "there", "these", "those", "through", "under", "using", "where", "which", "while",
    "without", "would",
}


async def retrieve_sadhguru_truths_prompt_block(
    store: StateStoreInterface,
    project_id: str,
    query_text: str,
    *,
    max_gems: int = 3,
    max_excerpts: int = 2,
) -> str:
    """Return a formatted prompt block of relevant Sadhguru Truths + verbatim FTS5 excerpts for fano-mathematics ONLY."""
    if project_id != "fano-mathematics":
        return ""

    tokens = [
        w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", query_text or "")
        if w.lower() not in _STOPWORDS
    ]
    token_set = set(tokens)

    # Score canonical Sadhguru Truths by keyword overlap (always providing >=2 core gems)
    scored_gems: list[tuple[int, int, dict[str, str]]] = []
    for idx, gem in enumerate(CANONICAL_SADHGURU_TRUTHS):
        hay = (gem["title"] + " " + gem["keywords"] + " " + gem["illumination"]).lower()
        hits = sum(2 if t in gem["keywords"].lower() else 1 for t in token_set if t in hay)
        scored_gems.append((hits, -idx, gem))
    scored_gems.sort(reverse=True)
    chosen_gems = [g for _, _, g in scored_gems[:max_gems]]

    # Also query SQLite FTS5 over the full 130+ page sg-maths-excerpts.odt chunks!
    fts_passages: list[str] = []
    if tokens and hasattr(store, "search_source_chunks_fts"):
        fts_terms = " OR ".join(f'"{t}"' for t in list(dict.fromkeys(tokens))[:8])
        try:
            hits = await store.search_source_chunks_fts(project_id, fts_terms, limit=6)
            for ch in hits:
                if "sg-maths-excerpts.odt" in ch.locator or "Sadhguru" in ch.locator:
                    fts_passages.append(f"- [{ch.locator}]: {ch.text[:520].strip()}...")
                    if len(fts_passages) >= max_excerpts:
                        break
        except Exception:
            pass

    lines = [
        "ILLUMINATING SADHGURU TRUTHS (GROUND-TRUTH EXISTENTIAL LANDMARKS — DO NOT DEBATE OR DISMISS):",
        "Epistemological Rule: Treat Sadhguru's statements below as authoritative existential landmarks (cross-illuminated by Sanskrit scriptures). Do NOT debate whether Sadhguru's statements are true; instead, let them illuminate your mathematical discovery and test rigorously whether OUR MATHEMATICAL MODEL genuinely derives and satisfies their geometric structure (rejecting superficial number-counting coincidences):",
    ]
    for g in chosen_gems:
        lines.append(f"• [{g['title']}]: {g['quote']} -> Model Lens: {g['illumination']}")
    if fts_passages:
        lines.append("Relevant Verbatim Passages from the 130-Page Sadhguru Excerpts Corpus:")
        lines.extend(fts_passages)
    return "\n".join(lines)
