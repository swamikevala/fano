"""Subscription CLI transports. Only final answers cross the adapter boundary."""

import asyncio
import json
import os
import signal
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

from orchestrator.src.quota import AccountSpec, SubscriptionPoolGovernor
from shared.models import TokenUsage


class RunStatus(StrEnum):
    OK = "ok"
    BLOCKED = "blocked"
    LIMITED = "limited"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


@dataclass(frozen=True)
class CLIRunResult:
    status: RunStatus
    account_id: str | None
    text: str = ""
    usage: TokenUsage | None = None


async def _terminate_group(proc):
    # The leader can exit before a descendant that still holds a pipe.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        await asyncio.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


class LaunchError(OSError):
    """No executable was started."""


async def run_process(argv, *, stdin, home, workdir, timeout):
    """Run an owned session, including cleanup if cancelled during spawn."""
    launch = asyncio.create_task(asyncio.create_subprocess_exec(
        *argv, cwd=workdir, start_new_session=True,
        env={"HOME": str(home), "PATH": f"{Path(home) / '.local/bin'}:/usr/local/bin:{os.defpath}", "LANG": "C.UTF-8"},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    ))
    try:
        try:
            proc = await asyncio.shield(launch)
        except OSError as exc:
            raise LaunchError(str(exc)) from exc
        stdout, stderr = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout)
    except (TimeoutError, asyncio.CancelledError):
        with suppress(OSError):
            await asyncio.shield(_terminate_group(await launch))
        raise
    return proc.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")


class _Adapter:
    def __init__(self, account: AccountSpec):
        self.account = account

    async def run(self, prompt, *, workdir=".", timeout=30):
        key = self.account.account_id
        workdir = Path(workdir).resolve()
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "answer"
            args, stdin = self.command(prompt, workdir, output)
            try:
                code, stdout, stderr = await run_process(
                    [self.account.binary, *args], stdin=stdin, home=self.account.home,
                    workdir=workdir, timeout=timeout,
                )
            except TimeoutError:
                return CLIRunResult(RunStatus.INTERRUPTED, key)
            except LaunchError:
                return CLIRunResult(RunStatus.BLOCKED, key)
            except OSError:
                return CLIRunResult(RunStatus.FAILED, key)
            if code and any(marker in stderr.lower() for marker in (
                "rate limit", "rate_limit", "quota exceeded", "http 429", "usage limit",
            )):
                return CLIRunResult(RunStatus.LIMITED, key)
            try:
                result = self.parse(stdout, output)
                if code and result.status == RunStatus.OK:
                    return CLIRunResult(RunStatus.FAILED, key, usage=result.usage)
                return result
            except (OSError, ValueError, TypeError, AttributeError):
                return CLIRunResult(RunStatus.FAILED, key)


_NO_TOOLS_PREFIX = (
    "IMPORTANT: Do not invoke any shell commands, file tools, or subagents; "
    "respond directly in text from mathematical reasoning. "
    "Keep your response focused, dense with mathematical insight, and under 600 words.\n\n"
)


class CodexCLIAdapter(_Adapter):
    def command(self, prompt, workdir, output):
        body = (_NO_TOOLS_PREFIX + prompt) if len(prompt) > 80 else prompt
        return [
            "exec", "--ephemeral", "--sandbox", "read-only", "-C", workdir,
            "-o", output, "--skip-git-repo-check", "--no-subagents", "--effort", "medium", "-",
        ], body

    def parse(self, stdout, output):
        text = output.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("Empty final answer")
        return CLIRunResult(RunStatus.OK, self.account.account_id, text)


class _JSONAdapter(_Adapter):
    answer_key: str

    def parse(self, stdout, output):
        data = json.loads(stdout)
        status = str(data.get("status", "ok")).lower()
        if status in ("limited", "rate_limit_exceeded"):
            return CLIRunResult(RunStatus.LIMITED, self.account.account_id)
        text = data.get(self.answer_key)
        if (data.get("is_error") or data.get("error") or status not in ("ok", "success")
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("No successful final answer")
        counts = data.get("usage") or {}
        prompt = counts.get("input_tokens", counts.get("prompt_tokens", 0))
        completion = counts.get("output_tokens", counts.get("completion_tokens", 0))
        total = counts.get("total_tokens", prompt + completion)
        if any(type(n) is not int or n < 0 for n in (prompt, completion, total)):
            raise ValueError("Invalid usage")
        usage = TokenUsage(prompt, completion, total, 0.0) if total else None
        return CLIRunResult(RunStatus.OK, self.account.account_id, text, usage)


class GeminiCLIAdapter(_JSONAdapter):
    answer_key = "response"

    def command(self, prompt, workdir, output):
        body = (_NO_TOOLS_PREFIX + prompt) if len(prompt) > 80 else prompt
        return ["-p", body, "--output-format", "json", "--no-server", "--disable-slash-commands", "--effort", "medium"], ""


class ClaudeCLIAdapter(_JSONAdapter):
    answer_key = "result"

    def command(self, prompt, workdir, output):
        body = (_NO_TOOLS_PREFIX + prompt) if len(prompt) > 80 else prompt
        return ["-p", "--output-format", "json", "--tools", ""], body


class CLIBackendPool:
    adapters = {"codex": CodexCLIAdapter, "gemini": GeminiCLIAdapter, "claude": ClaudeCLIAdapter}

    def __init__(self, governor: SubscriptionPoolGovernor):
        self.governor = governor

    async def run(self, family, prompt, *, workdir=".", timeout=30, estimated_tokens=None):
        last = CLIRunResult(RunStatus.LIMITED, None)
        if family not in self.adapters:
            return CLIRunResult(RunStatus.BLOCKED, None)
        attempted = set()
        while reservation := self.governor.reserve(family, estimated_tokens):
            key = reservation.account.account_id
            if key in attempted:
                self.governor.settle(reservation.reservation_id, actual_tokens=None, status="unspent")
                break
            attempted.add(key)
            status, tokens = "estimate", None
            try:
                adapter = self.adapters[family](reservation.account)
                last = await adapter.run(prompt, workdir=workdir, timeout=timeout)
                if last.usage and last.usage.total_tokens:
                    status, tokens = "exact", last.usage.total_tokens
                elif last.status == RunStatus.BLOCKED:
                    status = "unspent"
                elif last.status == RunStatus.LIMITED:
                    status = "limited"
            finally:
                self.governor.settle(reservation.reservation_id, actual_tokens=tokens, status=status)
            if last.status != RunStatus.LIMITED:
                break
        return last
