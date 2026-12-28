"""MathOverflow-style MathJax + Markdown server-side rendering helpers.

Protects LaTeX math spans ($...$, $$...$$, \\(...\\), \\[...\\], \\begin{...}...\\end{...})
and fenced/inline code blocks before running Python-Markdown so underscores, asterisks,
and angle brackets (<, >) inside mathematical expressions are never mangled by Markdown
or parsed as stray HTML tags before MathJax typesets the DOM.
"""

from __future__ import annotations

import html
import re
import markdown
from markupsafe import Markup

_FENCED_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

# Order matters: display math & environments before inline $...$
_MATH_PATTERNS = re.compile(
    r"(\$\$.+?\$\$"
    r"|\\\[.+?\\\]"
    r"|\\begin\{(?:equation\*?|align\*?|aligned|gather\*?|cases|pmatrix|bmatrix|vmatrix|matrix|CD)\}.+?\\end\{(?:equation\*?|align\*?|aligned|gather\*?|cases|pmatrix|bmatrix|vmatrix|matrix|CD)\}"
    r"|\\\(.+?\\\)"
    r"|(?<!\\)\$(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$)",
    re.DOTALL,
)

_UNSAFE_HTML_RE = re.compile(r"<\s*/?\s*(?:script|iframe|object|embed)\b[^>]*>", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"\[\[([^\[\]|]+)(?:\|([^\[\]]+))?\]\]")


def _slugify_wiki_target(target: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", target.strip().lower()).strip("-")
    return s[:72] or "entry"


def _expand_wiki_links(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        target = m.group(1).strip()
        label = (m.group(2) or target).strip()
        href = f"/wiki/{html.escape(target if target.startswith(('ch-', 'hub-', 'thm-', 'obs-', 'res-', 'ins-')) else _slugify_wiki_target(target))}"
        return f'<a class="wiki-xref" href="{href}">{html.escape(label)}</a>'
    return _WIKI_LINK_RE.sub(_repl, text)


def math_truncate(text: str | None, limit: int = 220) -> str:
    """Truncate text without slicing in the middle of a LaTeX math delimiter."""
    if not text:
        return ""
    s = str(text)
    if len(s) <= limit:
        return s
    for m in _MATH_PATTERNS.finditer(s):
        start, end = m.span()
        if start < limit < end:
            # Prefer including the full formula if reasonably short; otherwise cut before it
            if end <= limit + 80:
                return s[:end] + ("..." if end < len(s) else "")
            return s[:start].rstrip() + "..."
    return s[:limit].rstrip() + "..."


def _protect_code_and_math(raw: str) -> tuple[str, dict[str, str]]:
    tokens: dict[str, str] = {}
    counter = 0

    def _put(rendered_html: str) -> str:
        nonlocal counter
        key = f"@@FANOMATHTOKEN{counter}@@"
        counter += 1
        tokens[key] = rendered_html
        return key

    def _repl_fenced(m: re.Match[str]) -> str:
        lang = (m.group(1) or "").strip().lower()
        body = m.group(2)
        if lang == "mermaid":
            return _put(f'<div class="mermaid">{html.escape(body)}</div>')
        cls = f' class="language-{html.escape(lang)}"' if lang else ""
        return _put(f"<pre><code{cls}>{html.escape(body)}</code></pre>")

    text = _FENCED_RE.sub(_repl_fenced, raw)
    text = _INLINE_CODE_RE.sub(lambda m: _put(f"<code>{html.escape(m.group(1))}</code>"), text)

    def _repl_math(m: re.Match[str]) -> str:
        span = m.group(0)
        # Avoid treating plain currency like "$20 to $90" as LaTeX
        if span.startswith("$") and not span.startswith("$$"):
            inner = span[1:-1]
            if inner and inner[0].isdigit() and not any(c in inner for c in "\\^_=+-*/{}()"):
                return span
        return _put(html.escape(span, quote=False))

    text = _MATH_PATTERNS.sub(_repl_math, text)
    return text, tokens


def _restore_tokens(rendered: str, tokens: dict[str, str]) -> str:
    for key, val in tokens.items():
        rendered = rendered.replace(key, val)
    return rendered


def render_math_markdown(text: str | None) -> Markup:
    """Render block Markdown + protected MathJax LaTeX + optional ---PROOF_ROOM--- drawer."""
    if not text:
        return Markup("")
    raw = _UNSAFE_HTML_RE.sub("", str(text))
    if "---PROOF_ROOM---" in raw:
        guide_part, proof_part = raw.split("---PROOF_ROOM---", 1)
        guide_html = str(render_math_markdown(guide_part.strip()))
        proof_html = str(render_math_markdown(proof_part.strip()))
        return Markup(
            f'<div class="math-prose">{guide_html}</div>'
            f'<details class="proof-room"><summary>Show me why (Proof Room &amp; Verification Dossier)</summary>'
            f'<div class="math-prose proof-room-body">{proof_html}</div></details>'
        )

    protected, tokens = _protect_code_and_math(raw)
    protected = _expand_wiki_links(protected)
    rendered = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    restored = _restore_tokens(rendered, tokens)
    return Markup(f'<div class="math-prose">{restored}</div>')


def render_math_inline(text: str | None) -> Markup:
    """Render inline Markdown + protected MathJax LaTeX without outer block <p> wrapper."""
    if not text:
        return Markup("")
    raw = _UNSAFE_HTML_RE.sub("", str(text)).strip()
    protected, tokens = _protect_code_and_math(raw)
    escaped = html.escape(protected, quote=False)
    escaped = _expand_wiki_links(escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", escaped)
    restored = _restore_tokens(escaped, tokens)
    return Markup(restored)
