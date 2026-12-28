"""Bounded external document downloads and local, locator-preserving extraction."""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import re
import socket
import tempfile
import zipfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree as ET

import aiohttp
from yarl import URL


class DocumentChunk(NamedTuple):
    locator: str
    text: str


@dataclass(frozen=True)
class DownloadedDocument:
    url: str
    content_type: str
    sha256: str
    cache_path: Path
    chunks: tuple[DocumentChunk, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(chunk.text for chunk in self.chunks)


Resolver = Callable[[str, int], Awaitable[Sequence[str]]]
Transport = Callable[[str, str, int], Awaitable[tuple[int, Mapping[str, str], bytes]]]
_REDIRECTS = {301, 302, 303, 307, 308}
_CHUNK_SIZE = 3000


async def _resolve(host: str, port: int) -> list[str]:
    addresses = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [address[4][0] for address in addresses]


async def _pin(url: URL, resolver: Resolver) -> str:
    host = url.raw_host
    if (url.scheme not in {"http", "https"} or not host or not url.port
            or "@" in url.raw_authority or "%" in host):
        raise ValueError("Expected an HTTP(S) URL without credentials or zone identifiers")
    name = host.rstrip(".").lower()
    if not name or name == "localhost" or name.endswith(".localhost"):
        raise ValueError("Local host is forbidden")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        addresses = [ipaddress.ip_address(ip) for ip in await resolver(host, url.port)]
    if not addresses:
        raise ValueError("No addresses for source host")
    for ip in addresses:
        if (not ip.is_global or ip.is_multicast or ip.is_reserved
                or (ip.version == 6 and (ip.is_site_local or ip.scope_id is not None))):
            raise ValueError("Source address is not public unicast")
    preferred = next((ip for ip in addresses if ip.version == 4), addresses[0])
    return str(preferred)


async def _fetch(url: str, pinned_ip: str, max_bytes: int) -> tuple[int, Mapping[str, str], bytes]:
    """Connect only to the validated literal. Keep the original HTTP and TLS identity."""
    target = URL(url)
    headers = {
        "Host": target.raw_authority,
        "Accept-Encoding": "identity",
        "User-Agent": "FanoResearchBot/3.0 (+https://github.com/swamikevala/fano; foundational-math-research)",
    }
    async with aiohttp.ClientSession(
        trust_env=False, auto_decompress=False, timeout=aiohttp.ClientTimeout(total=30),
    ) as session:
        async with session.get(
            target.with_host(pinned_ip), headers=headers,
            server_hostname=target.raw_host, allow_redirects=False,
        ) as response:
            if not 200 <= response.status < 300:
                return response.status, response.headers, b""
            if response.content_length is not None and response.content_length > max_bytes:
                raise ValueError("Download exceeds max_bytes")
            data = bytearray()
            async for block in response.content.iter_chunked(65536):
                if len(data) + len(block) > max_bytes:
                    raise ValueError("Download exceeds max_bytes")
                data.extend(block)
            return response.status, response.headers, bytes(data)


class _HTMLText(HTMLParser):
    _blocks = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}
    _hidden = {"script", "style", "head", "template"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._hidden:
            self.hidden += 1
        if tag in self._blocks:
            self.handle_data("\n")

    def handle_endtag(self, tag):
        if tag in self._hidden:
            self.hidden = max(0, self.hidden - 1)
        if tag in self._blocks:
            self.handle_data("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _html(text: str) -> str:
    parser = _HTMLText()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def _latex(text: str) -> str:
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    text = text.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    # Preserve the source notation in mathematical expressions.
    return re.sub(r"\\(?:section|subsection|chapter|title|emph|textbf|textit)\*?\{([^{}]*)\}", r"\1", text)


def _xml(data: bytes, *, odt: bool) -> list[tuple[str, str]]:
    # Decode once before inspection and parsing so a different XML encoding
    # cannot hide a declaration from the check.
    text = data.decode("utf-8-sig")
    if "\x00" in text or re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.I):
        raise ValueError("Unsafe XML declaration")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("Invalid source XML") from exc
    if odt:
        paragraphs = ["".join(el.itertext()) for el in root.iter()
                      if el.tag.split("}")[-1] in {"h", "p"}]
        return [("content.xml", "\n".join(paragraphs))]
    entries = [el for el in root.iter() if el.tag.split("}")[-1] == "entry"]
    sections = []
    for index, entry in enumerate(entries or [root], 1):
        parts = []
        for field in entry:
            if field.tag.split("}")[-1] in {"title", "summary", "content"}:
                value = "".join(field.itertext())
                parts.append(_html(value) if field.get("type") == "html" else value)
        sections.append((f"entry {index}", "\n".join(parts)))
    return sections


def _sections(name: str, mime: str, data: bytes) -> list[tuple[str, str]]:
    suffix = Path(name).suffix.lower()
    if mime in {"application/atom+xml", "application/xml", "text/xml"} or suffix in {".xml", ".atom"}:
        return _xml(data, odt=False)
    text = data.decode("utf-8-sig")
    if mime in {"text/html", "application/xhtml+xml"} or suffix in {".html", ".htm"}:
        text = _html(text)
    elif mime in {"application/x-tex", "application/x-latex", "text/x-tex"} or suffix in {".tex", ".latex"}:
        text = _latex(text)
    return [(name or "text", text)]


def _read_member(archive: zipfile.ZipFile, item: zipfile.ZipInfo) -> bytes:
    # ZipExtFile bounds DEFLATE output on sized reads. Other codecs can
    # allocate unbounded output internally before returning to the caller.
    if item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValueError("Unsupported archive compression")
    with archive.open(item) as member:
        data = member.read(item.file_size + 1)
    if len(data) != item.file_size:
        raise ValueError("Invalid archive entry size")
    return data


def _chunks(sections: list[tuple[str, str]], limit: int) -> tuple[DocumentChunk, ...]:
    chunks = []
    for locator, text in sections:
        limit -= len(text.encode("utf-8"))
        if limit < 0:
            raise ValueError("Text exceeds max_extracted_bytes")
        start = 0
        while start < len(text):
            end = min(start + _CHUNK_SIZE, len(text))
            if end < len(text):
                split = max(text.rfind(c, start, end) for c in (" ", "\n"))
                if split > start:
                    end = split + 1
            part = text[start:end].strip()
            if part:
                chunks.append(DocumentChunk(f"{locator}#char={start}", part))
            start = end
    return tuple(chunks)


class ExternalSourceDownloader:
    """Resolver(host, port) and transport(url, pinned_ip, max_bytes) are async."""

    def __init__(
        self, cache_dir: str | Path, *, max_bytes: int = 10_485_760,
        max_extracted_bytes: int = 10_485_760, max_archive_entries: int = 128,
        max_redirects: int = 5, resolver: Resolver = _resolve, transport: Transport = _fetch,
        pdftotext_cmd: str = "pdftotext",
    ):
        if min(max_bytes, max_extracted_bytes, max_archive_entries) <= 0 or max_redirects < 0:
            raise ValueError("Invalid download limits")
        self.cache_dir = Path(cache_dir)
        self.max_bytes = max_bytes
        self.max_extracted_bytes = max_extracted_bytes
        self.max_archive_entries = max_archive_entries
        self.max_redirects = max_redirects
        self.resolver = resolver
        self.transport = transport
        self.pdftotext_cmd = pdftotext_cmd

    async def download(self, url: str) -> DownloadedDocument:
        target = URL(url)
        for hop in range(self.max_redirects + 1):
            ip = await _pin(target, self.resolver)
            status, headers, body = await self.transport(str(target), ip, self.max_bytes)
            headers = {key.lower(): value for key, value in headers.items()}
            if len(body) > self.max_bytes:
                raise ValueError("Download exceeds max_bytes")
            if status in _REDIRECTS:
                if hop == self.max_redirects or not headers.get("location"):
                    raise ValueError("Invalid or excessive redirects")
                target = target.join(URL(headers["location"]))
                continue
            if not 200 <= status < 300:
                raise ValueError(f"Source returned HTTP {status}")
            if headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("Unsupported HTTP content encoding")
            break

        mime = headers.get("content-type", "").partition(";")[0].strip().lower()
        chunks = await self._extract(target.name, mime, body)
        digest = hashlib.sha256(body).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / digest
        with tempfile.TemporaryDirectory(dir=self.cache_dir) as staging:
            tmp = Path(staging) / digest
            tmp.write_bytes(body)
            tmp.replace(path)
        return DownloadedDocument(str(target), mime, digest, path, chunks)

    async def _extract(self, name: str, mime: str, body: bytes) -> tuple[DocumentChunk, ...]:
        suffix = Path(name).suffix.lower()
        odt = mime == "application/vnd.oasis.opendocument.text" or suffix == ".odt"
        if odt or suffix == ".zip" or mime == "application/zip" or body.startswith(b"PK\x03\x04"):
            sections = self._archive(body, odt)
        elif suffix == ".pdf" or mime == "application/pdf" or body.startswith(b"%PDF-"):
            text = await self._pdf(body)
            sections = [(f"page {i}", page) for i, page in enumerate(text.split("\f"), 1)]
        else:
            sections = _sections(name, mime, body)
        return _chunks(sections, self.max_extracted_bytes)

    def _archive(self, body: bytes, odt: bool) -> list[tuple[str, str]]:
        try:
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                entries = archive.infolist()
                if len(entries) > self.max_archive_entries:
                    raise ValueError("Too many archive entries")
                if sum(info.file_size for info in entries) > self.max_extracted_bytes:
                    raise ValueError("Archive exceeds max_extracted_bytes")
                if odt:
                    return _xml(_read_member(archive, archive.getinfo("content.xml")), odt=True)
                sections = []
                for item in entries:
                    if item.is_dir():
                        continue
                    suffix = Path(item.filename).suffix.lower()
                    if suffix in {".zip", ".odt"}:
                        raise ValueError("Nested archives are unsupported")
                    if suffix not in {".txt", ".md", ".markdown", ".html", ".htm", ".tex", ".latex", ".atom", ".xml"}:
                        continue
                    for locator, text in _sections(item.filename, "", _read_member(archive, item)):
                        if locator != item.filename:
                            locator = f"{item.filename}/{locator}"
                        sections.append((locator, text))
                return sections
        except (zipfile.BadZipFile, KeyError, RuntimeError) as exc:
            raise ValueError("Invalid source archive") from exc

    async def _pdf(self, body: bytes) -> str:
        # A regular input file avoids pipe deadlock while we bound stdout.
        with tempfile.TemporaryFile() as source:
            source.write(body)
            source.seek(0)
            proc = await asyncio.create_subprocess_exec(
                self.pdftotext_cmd, "-enc", "UTF-8", "-", "-", stdin=source,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            output = bytearray()
            try:
                async with asyncio.timeout(30):
                    while block := await proc.stdout.read(65536):
                        if len(output) + len(block) > self.max_extracted_bytes:
                            raise ValueError("PDF exceeds max_extracted_bytes")
                        output.extend(block)
                    if await proc.wait():
                        raise ValueError("PDF conversion failed")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    # Drain buffered stdout so a paused pipe cannot block wait().
                    await proc.communicate()
        return output.decode("utf-8")
