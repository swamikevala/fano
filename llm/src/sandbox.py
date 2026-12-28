"""Fail-closed Python verification in a disposable bubblewrap filesystem."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from llm.src.cli_adapters import run_process


class SandboxStatus(StrEnum):
    OK = "ok"
    EXECUTION_FAILURE = "execution_failure"
    TIMEOUT = "timeout"
    ISOLATION_UNAVAILABLE = "isolation_unavailable"


@dataclass(frozen=True)
class SandboxResult:
    status: SandboxStatus
    stdout: str = ""
    stderr: str = ""


class BwrapSandbox:
    def __init__(self, binary="bwrap"):
        self.binary = binary

    async def run(self, code: str, *, timeout: float = 10) -> SandboxResult:
        args = [self.binary, "--unshare-net", "--unshare-pid", "--die-with-parent"]
        for path in ("/usr", "/lib", "/lib64"):
            if Path(path).exists():
                args.extend(["--ro-bind", path, path])
        # A startup marker distinguishes namespace/setup errors from Python errors.
        marker = "FANO_PYTHON_STARTED\n"
        bootstrap = f"import sys; sys.stderr.write({marker!r}); sys.stderr.flush(); exec(sys.stdin.read())"
        args.extend(["--tmpfs", "/tmp", "--chdir", "/tmp", "--proc", "/proc", "--dev", "/dev",
                     "--", "/usr/bin/python3", "-I", "-S", "-c", bootstrap])
        try:
            rc, stdout, stderr = await run_process(
                args, stdin=code, home="/tmp", workdir="/", timeout=timeout,
            )
        except TimeoutError:
            return SandboxResult(SandboxStatus.TIMEOUT)
        except OSError as exc:
            return SandboxResult(SandboxStatus.ISOLATION_UNAVAILABLE, stderr=str(exc))
        before, started, error = stderr.partition(marker)
        if not started:
            return SandboxResult(SandboxStatus.ISOLATION_UNAVAILABLE, stderr=stderr)
        status = SandboxStatus.EXECUTION_FAILURE if rc else SandboxStatus.OK
        return SandboxResult(status, stdout, before + error)
