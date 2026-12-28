"""Offline external-source tests. No real DNS lookups or HTTP connections."""

import hashlib
import io
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from researcher.src.downloader import ExternalSourceDownloader


PUBLIC = "93.184.216.34"
URL = "https://source.example/paper"


def _downloader(tmp_path, data=b"text", mime="text/plain", **options):
    options.setdefault("resolver", AsyncMock(return_value=[PUBLIC]))
    options.setdefault("transport", AsyncMock(return_value=(200, {"Content-Type": mime}, data)))
    return ExternalSourceDownloader(tmp_path, **options)


def _archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return stream.getvalue()


@pytest.mark.parametrize("url", [
    "file:///etc/hosts", "ftp://example.org", "http://localhost", "http://LocalHost.:80",
    "http://127.0.0.1", "http://10.1.2.3", "http://192.168.10.1", "http://169.254.169.254",
    "http://[::1]", "http://[fe80::1]", "http://[fc00::1]", "http://[::ffff:127.0.0.1]",
    "http://100.64.0.1", "http://224.0.0.1", "https://user@source.example/",
])
async def test_reject_unsafe_url_before_dns(tmp_path, url):
    downloader = _downloader(tmp_path)
    with pytest.raises(ValueError):
        await downloader.download(url)
    downloader.resolver.assert_not_awaited()
    downloader.transport.assert_not_awaited()


@pytest.mark.parametrize("answers", [[], [PUBLIC, "10.0.0.4"], ["::1", PUBLIC], ["100.127.255.255"]])
async def test_all_addresses_must_be_public(tmp_path, answers):
    downloader = _downloader(tmp_path, resolver=AsyncMock(return_value=answers))
    with pytest.raises(ValueError):
        await downloader.download(URL)
    downloader.transport.assert_not_awaited()


@pytest.mark.parametrize("location", ["http://127.0.0.1/", "//localhost/", "file:///local", "/next"])
async def test_redirect_is_revalidated_even_on_same_host(tmp_path, location):
    resolver = AsyncMock(side_effect=[[PUBLIC], ["169.254.169.254"]])
    transport = AsyncMock(return_value=(302, {"Location": location}, b""))
    downloader = _downloader(tmp_path, resolver=resolver, transport=transport)
    with pytest.raises(ValueError):
        await downloader.download(URL)
    transport.assert_awaited_once_with(URL, PUBLIC, downloader.max_bytes)


async def test_manual_redirects_and_limit(tmp_path):
    transport = AsyncMock(side_effect=[
        (301, {"location": "/two"}, b""),
        (307, {"Location": "//second.example:8443/three"}, b""),
        (200, {"content-type": "text/plain"}, b"done"),
    ])
    resolver = AsyncMock(side_effect=[[PUBLIC], ["1.1.1.1"], ["2606:4700:4700::1111"]])
    doc = await _downloader(tmp_path, transport=transport, resolver=resolver).download(URL)
    assert doc.url == "https://second.example:8443/three"
    assert doc.text == "done"
    assert [call.args[1] for call in transport.await_args_list] == [PUBLIC, "1.1.1.1", "2606:4700:4700::1111"]
    assert resolver.await_args.args == ("second.example", 8443)
    looping = AsyncMock(return_value=(302, {"location": "/two"}, b""))
    with pytest.raises(ValueError, match="redirect"):
        await _downloader(tmp_path, transport=looping, max_redirects=1).download(URL)
    assert looping.await_count == 2


async def test_http_transport_pins_ip_and_preserves_identity(tmp_path):
    async def stream(size):
        yield b"abc"
        yield b"de"

    with patch("researcher.src.downloader.aiohttp.ClientSession") as client:
        session = MagicMock()
        client.return_value.__aenter__.return_value = session
        response = session.get.return_value.__aenter__.return_value
        response.status = 200
        response.headers = {}
        response.content_length = None
        response.content.iter_chunked = MagicMock(side_effect=stream)
        downloader = ExternalSourceDownloader(tmp_path, resolver=AsyncMock(return_value=[PUBLIC]), max_bytes=4)
        with pytest.raises(ValueError, match="max_bytes"):
            await downloader.download("https://source.example:8443/doc?q=abc")
        assert client.call_args.kwargs["trust_env"] is False
        assert client.call_args.kwargs["auto_decompress"] is False
        assert str(session.get.call_args.args[0]) == f"https://{PUBLIC}:8443/doc?q=abc"
        options = session.get.call_args.kwargs
        assert options["headers"]["Host"] == "source.example:8443"
        assert options["server_hostname"] == "source.example"
        assert options["allow_redirects"] is False
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("option", ["max_bytes", "max_extracted_bytes"])
async def test_byte_limits_and_cache(tmp_path, option):
    body = "शिव".encode()
    with pytest.raises(ValueError, match=option):
        await _downloader(tmp_path, body, **{option: len(body) - 1}).download(URL)
    assert not list(tmp_path.iterdir())
    first = await _downloader(tmp_path, body, **{option: len(body)}).download(URL)
    second = await _downloader(tmp_path, body).download(URL + ".txt")
    digest = hashlib.sha256(body).hexdigest()
    assert first.sha256 == digest
    assert first.cache_path == second.cache_path == tmp_path / digest
    assert first.cache_path.read_bytes() == body
    assert list(tmp_path.iterdir()) == [first.cache_path]


@pytest.mark.parametrize(("path", "mime", "data", "expected"), [
    (".txt", "text/plain", b"alpha\nbeta", "alpha\nbeta"),
    (".md", "text/markdown", b"# Heading\n\nBody", "# Heading\n\nBody"),
    ("", "text/html; charset=utf-8",
     b"<head><style>css</style></head><p>A &amp; <b>B</b></p><script>hidden</script>", "A & B"),
    (".tex", "text/plain", br"\begin{document}\section{Result} $x^2$ % note" + b"\n" + br"\end{document}",
     "Result $x^2$"),
    ("", "application/atom+xml",
     b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>T</title>'
     b'<summary type="html">&lt;b&gt;first&lt;/b&gt;</summary></entry>'
     b"<entry><content>second</content></entry></feed>", "T\nfirst\n\nsecond"),
    (".odt", "application/octet-stream", _archive({
        "content.xml": b'<doc xmlns:t="urn:text"><t:h>Title</t:h><t:p>Some <t:span>text</t:span></t:p></doc>',
        "styles.xml": b"<ignore/>",
    }), "Title\nSome text"),
    ("", "application/zip", _archive({
        "notes/a.md": b"First", "b.html": b"<p>Second</p>", "pic.jpg": b"\xff",
    }), "First\n\nSecond"),
])
async def test_extract_formats(tmp_path, path, mime, data, expected):
    doc = await _downloader(tmp_path, data, mime).download(URL + path)
    assert doc.text == expected
    assert all(chunk.locator and chunk.text for chunk in doc.chunks)
    if mime == "application/zip":
        assert "notes/a.md" in doc.chunks[0].locator
        assert "b.html" in doc.chunks[1].locator
    if mime == "application/atom+xml":
        assert "entry 2" in doc.chunks[1].locator


async def test_long_text_has_distinct_locations(tmp_path):
    doc = await _downloader(tmp_path, b"word " * 2000).download(URL)
    assert len({c.locator for c in doc.chunks}) == len(doc.chunks) > 1
    assert doc.text.split() == ["word"] * 2000


@pytest.mark.parametrize("data", [
    b"<!DOCTYPE feed><feed/>", b"<!ENTITY example 'text'><feed/>",
    "<!DOCTYPE feed><feed/>".encode("utf-16"),
])
async def test_unsafe_xml_rejected_inside_and_outside_archives(tmp_path, data):
    for body, suffix in [(data, ".xml"), (_archive({"content.xml": data}), ".odt"),
                         (_archive({"data.atom": data}), ".zip")]:
        with pytest.raises(ValueError):
            await _downloader(tmp_path, body).download(URL + suffix)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("suffix", [".zip", ".odt"])
async def test_archive_limits(tmp_path, suffix):
    body = _archive({"content.xml": b"<p>ok</p>", "large.txt": b"a" * 10000})
    with pytest.raises(ValueError, match="archive entries"):
        await _downloader(tmp_path, body, max_archive_entries=1).download(URL + suffix)
    with pytest.raises(ValueError, match="max_extracted_bytes"):
        await _downloader(tmp_path, body, max_extracted_bytes=10000).download(URL + suffix)
    assert not list(tmp_path.iterdir())


async def test_reject_unsupported_archives(tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_BZIP2) as archive:
        archive.writestr("text.txt", "some text")
    for data in (stream.getvalue(), b"broken", _archive({"inner.zip": b"nested"})):
        with pytest.raises(ValueError):
            await _downloader(tmp_path, data).download(URL + ".zip")
    assert not list(tmp_path.iterdir())


async def test_pdf_pages_and_output_limit(tmp_path):
    with patch("researcher.src.downloader.asyncio.create_subprocess_exec") as spawn:
        proc = spawn.return_value
        proc.stdout.read.side_effect = [b"one\x0ctwo", b""]
        proc.wait.return_value = 0
        proc.returncode = 0
        downloader = _downloader(tmp_path, b"%PDF-1.4", "application/pdf", pdftotext_cmd="converter")
        doc = await downloader.download(URL)
        assert spawn.await_args.args[0] == "converter"
        assert [c.text for c in doc.chunks] == ["one", "two"]
        assert "page 2" in doc.chunks[1].locator
        proc.stdout.read.side_effect = [b"oversized", b""]
        with pytest.raises(ValueError, match="max_extracted_bytes"):
            await _downloader(tmp_path, b"%PDF-", max_extracted_bytes=3).download(URL)
