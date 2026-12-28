"""Offline subscription transport, admission and isolation checks."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, patch

import pytest

from llm.src.cli_adapters import (
    CLIBackendPool, ClaudeCLIAdapter, CodexCLIAdapter, GeminiCLIAdapter, RunStatus,
)
from llm.src.client import LLMClient
from llm.src.sandbox import BwrapSandbox, SandboxStatus
from orchestrator.src.quota import AccountSpec, SubscriptionPoolGovernor
from shared.config import Config
from shared.errors import LLMError
from shared.models import BackendState


def executable(tmp_path, body, name="fake"):
    path = tmp_path / name
    path.write_text("#!/usr/bin/python3\nimport sys, os, json, pathlib\n" + body)
    path.chmod(0o700)
    return str(path)


def account(name="a", family="codex", binary="/missing", tier="primary"):
    return AccountSpec(name, family, binary, "/synthetic/" + name, tier, 1000000, 100000)


class TestAdapters:
    @pytest.mark.parametrize("answer", [None, "  ", "final"])
    async def test_codex_file_only(self, tmp_path, monkeypatch, answer):
        monkeypatch.setenv("INHERITED_TEST_KEY", "synthetic")
        binary = executable(tmp_path, f"""
assert sys.argv[1:6] == ['exec','--ephemeral','--sandbox','read-only','-C']
assert sys.argv[6] == os.getcwd() and sys.argv[7] == '-o' and sys.argv[-1] == '-'
assert sys.stdin.read() == 'prompt'
assert os.environ['HOME'] == '/synthetic/a' and 'INHERITED_TEST_KEY' not in os.environ
assert os.getsid(0) == os.getpid()
print('transcript')
print('other transcript', file=sys.stderr)
answer = {answer!r}
if answer is not None:
    pathlib.Path(sys.argv[8]).write_text(answer)
""")
        result = await CodexCLIAdapter(account(binary=binary)).run("prompt", workdir=tmp_path)
        assert result.status == (RunStatus.OK if answer == "final" else RunStatus.FAILED)
        assert result.text == (answer or "").strip()
        assert result.usage is None

    @pytest.mark.parametrize("adapter", [GeminiCLIAdapter, ClaudeCLIAdapter])
    async def test_json(self, tmp_path, adapter):
        binary = executable(tmp_path, f"""
if {adapter is GeminiCLIAdapter}:
    assert sys.argv[1:5] == ['-p','prompt','--output-format','json'] and '--no-server' in sys.argv
    key = 'response'
else:
    assert sys.argv[1:4] == ['-p','--output-format','json'] and '--tools' in sys.argv and sys.stdin.read() == 'prompt'
    key = 'result'
print(json.dumps({{key:'answer', 'usage':{{'input_tokens':2,'output_tokens':3}}}}))
""")
        result = await adapter(account(binary=binary)).run("prompt")
        assert result.status == RunStatus.OK and result.text == "answer"
        assert result.usage.total_tokens == 5

    async def test_limited_failover(self, tmp_path):
        limited = executable(tmp_path, "sys.exit('rate limit exceeded')", "limited")
        ok = executable(tmp_path, "pathlib.Path(sys.argv[8]).write_text('ok')")
        governor = SubscriptionPoolGovernor([account("a", binary=limited), account("b", binary=ok)])
        result = await CLIBackendPool(governor).run("codex", "prompt")
        assert result.status == RunStatus.OK and result.account_id == "b"
        assert governor.reserve("codex").account.account_id == "b"


def hanging_binary(tmp_path):
    return executable(tmp_path, f"""
import signal, time
directory = pathlib.Path({str(tmp_path)!r})
if not os.fork():
    signal.signal(signal.SIGTERM, lambda *_: (directory / 'term').touch())
    (directory / 'child').write_text(str(os.getpid()))
time.sleep(20)
""")


async def assert_child_stopped(tmp_path):
    assert (tmp_path / "term").exists()
    pid = (tmp_path / "child").read_text()
    for _ in range(100):
        try:
            if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
                return
        except FileNotFoundError:
            return
        await asyncio.sleep(0.01)
    pytest.fail("child survived process-group cleanup")


@pytest.mark.parametrize("cancel", [True, False])
async def test_adapters_group_cleanup(tmp_path, cancel):
    spec = replace(account(binary=hanging_binary(tmp_path)), five_hour_token_budget=100)
    governor = SubscriptionPoolGovernor([spec], default_call_token_estimate=98)
    task = asyncio.create_task(CLIBackendPool(governor).run("codex", "p", timeout=5 if cancel else 0.6))
    if cancel:
        for _ in range(200):
            if (tmp_path / "child").exists():
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await task).status == RunStatus.INTERRUPTED
    await assert_child_stopped(tmp_path)
    assert governor.reserve("codex", 1) is None


class TestGovernor:
    def test_concurrent_last_slice(self):
        spec = replace(account(), five_hour_token_budget=100)
        governor = SubscriptionPoolGovernor([spec])
        barrier = Barrier(2)

        def reserve():
            barrier.wait()
            return governor.reserve("codex", 98)

        with ThreadPoolExecutor(2) as workers:
            futures = [workers.submit(reserve) for _ in range(2)]
            winner, = [f.result() for f in futures if f.result()]
        governor.settle(winner.reservation_id, actual_tokens=0, status="estimate")
        with pytest.raises(ValueError):
            governor.settle(winner.reservation_id, actual_tokens=0, status="unspent")
        assert governor.reserve("codex", 1) is None
        for invalid in (0, -1):
            with pytest.raises(ValueError):
                governor.reserve("codex", invalid)

    async def test_unknown_codex_usage(self, tmp_path):
        binary = executable(tmp_path, "pathlib.Path(sys.argv[8]).write_text('answer')")
        spec = replace(account(binary=binary), five_hour_token_budget=100)
        governor = SubscriptionPoolGovernor([spec], default_call_token_estimate=98)
        result = await CLIBackendPool(governor).run("codex", "p")
        assert result.status == RunStatus.OK and result.usage is None
        assert governor.reserve("codex", 1) is None

    def test_live_pacing(self):
        settings = {"quotas.weekly_allowance_pct": 20}
        governor = SubscriptionPoolGovernor([account()], setting_getter=settings.get)
        assert governor.reserve("codex", 15000) is None
        settings["quotas.weekly_allowance_pct"] = 90
        assert governor.reserve("codex", 15000)
        settings["quotas.account.a.weekly_allowance_pct"] = 20
        assert governor.reserve("codex", 1) is None

    @pytest.mark.parametrize("hours", [5, 168])
    def test_windows(self, hours):
        now = 0
        spec = replace(account(), weekly_token_budget=1000, five_hour_token_budget=100)
        governor = SubscriptionPoolGovernor([spec], burst_factor=100, clock=lambda: now)
        r = governor.reserve("codex", 1)
        governor.settle(r.reservation_id, actual_tokens=98 if hours == 5 else 900, status="exact")
        now = hours * 3600 - 1
        assert governor.reserve("codex", 1) is None
        now += 1
        assert governor.reserve("codex", 1)

    def test_primary_rotation_and_standby(self):
        now = 0
        specs = [account("claude-" + name, "claude", tier="standby" if name in "cd" else "primary")
                 for name in "cdab"]
        governor = SubscriptionPoolGovernor(specs, clock=lambda: now)

        def take(name, status="limited"):
            r = governor.reserve("claude")
            assert r.account.account_id == "claude-" + name
            governor.settle(r.reservation_id, actual_tokens=None, status=status)

        take("a", "unspent")
        take("b")
        take("a")
        take("c")
        take("d", "estimate")
        now = 86399
        take("b")
        take("a")
        take("d")
        assert governor.reserve("claude") is None
        now += 1
        take("c")


@pytest.mark.parametrize("injected", [False, True])
async def test_client_cli(tmp_path, monkeypatch, injected):
    monkeypatch.setenv("SYNTHETIC_KEY", "fake")
    binary = executable(tmp_path, """
if sys.argv[2] == 'limited':
    sys.exit('quota exceeded')
print(json.dumps({'response':sys.argv[2], 'usage':{'prompt_tokens':3,'completion_tokens':4}}))
""")
    spec = account("agy-b", "gemini", binary)
    backend = "agy" if injected else "custom"
    llm = {"api_key_env": "SYNTHETIC_KEY", "models": {backend: "model"}}
    pool = None
    if injected:
        pool = CLIBackendPool(SubscriptionPoolGovernor([spec]))
    else:
        llm.update(transport="cli", cli_accounts=[asdict(spec)], backend_families={backend: "gemini"})
    config = Config.from_dict({"llm": llm, "consensus": {"backends": [backend]}})
    bus = AsyncMock()
    with patch("llm.src.client.aiohttp.ClientSession") as session:
        client = LLMClient(config, bus, cli_pool=pool)
        assert (await client.send(backend, "hello")).text == "hello"
        response = await client.send_structured(backend, "json", {"type": "object"})
        assert '"type": "object"' in response.text and "JSON" in response.text
        assert response.token_usage.total_tokens == 7
        for _ in range(5):
            with pytest.raises(LLMError) as error:
                await client.send(backend, "limited")
            assert error.value.is_transient
        assert client.get_backend_status(backend).state == BackendState.OPEN
        events = [call.args[0] for call in bus.publish.await_args_list]
        assert [e.topic for e in events] == ["llm.request.completed"] * 2 + ["llm.request.failed"] * 5
        assert events[0].payload["total_tokens"] == 7
        assert events[0].payload["account_id"] == events[2].payload["account_id"] == "agy-b"
        assert events[3].payload["account_id"] is None
        assert "prompt_tokens" in events[2].payload
        session.assert_not_called()
        session.return_value.post.assert_not_called()


class TestSandbox:
    @pytest.mark.parametrize("missing", [True, False])
    async def test_unavailable(self, tmp_path, missing):
        marker = tmp_path / "host-marker"
        binary = str(tmp_path / "missing") if missing else executable(
            tmp_path, "sys.exit('bwrap: creating new namespace failed: Operation not permitted')"
        )
        result = await BwrapSandbox(binary).run(f"open({str(marker)!r},'w').close()")
        assert result.status == SandboxStatus.ISOLATION_UNAVAILABLE
        assert not marker.exists()

    async def test_timeout(self, tmp_path):
        result = await BwrapSandbox(hanging_binary(tmp_path)).run("pass", timeout=0.6)
        assert result.status == SandboxStatus.TIMEOUT
        await assert_child_stopped(tmp_path)

    async def test_command(self):
        with patch("llm.src.sandbox.run_process", new_callable=AsyncMock) as runner:
            runner.return_value = (0, "7", "FANO_PYTHON_STARTED\n")
            result = await BwrapSandbox().run("print(7)")
            assert result.status == SandboxStatus.OK and result.stdout == "7"
            args = runner.await_args.args[0]
            assert {"--unshare-net", "--unshare-pid", "--die-with-parent"} <= set(args)
            assert "--ro-bind /usr /usr" in " ".join(args)
            assert "--tmpfs /tmp" in " ".join(args)
            runner.return_value = (1, "", "FANO_PYTHON_STARTED\nerror")
            assert (await BwrapSandbox().run("raise Exception")).status == SandboxStatus.EXECUTION_FAILURE

    async def test_local_isolation(self, tmp_path):
        marker = tmp_path / "private"
        marker.touch()
        result = await BwrapSandbox().run(f"import os; print(os.path.exists({str(marker)!r}))")
        if result.status == SandboxStatus.ISOLATION_UNAVAILABLE:
            assert result.stderr
            return
        assert result.status == SandboxStatus.OK and result.stdout.strip() == "False"


async def test_governor_missing_executable_unspent(tmp_path):
    spec = replace(account(binary=str(tmp_path / "missing")), five_hour_token_budget=100)
    governor = SubscriptionPoolGovernor([spec], default_call_token_estimate=98)
    result = await CLIBackendPool(governor).run("codex", "p")
    assert result.status == RunStatus.BLOCKED
    assert governor.reserve("codex")


def test_governor_prefers_lower_utilization():
    governor = SubscriptionPoolGovernor([account("a"), account("b")])
    first = governor.reserve("codex", 10)
    second = governor.reserve("codex", 1)
    assert first.account.account_id == "a" and second.account.account_id == "b"
    assert governor.reserve("codex", 1).account.account_id == "b"
