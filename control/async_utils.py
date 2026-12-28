"""Async-to-sync helper for Flask routes using a persistent dedicated asyncio loop thread.

Running all Flask coroutines on a single dedicated background event loop ensures:
1. Flask can serve HTTP with `threaded=True` (so browser keep-alive sockets and multi-tab
   requests never block one another), and
2. Concurrent coroutines sharing `StateStore` execute on the *same* asyncio event loop,
   satisfying `StateStore._exclusive()` same-loop contention semantics cleanly.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

_LOOP_LOCK = threading.Lock()
_BG_LOOP: asyncio.AbstractEventLoop | None = None
_BG_THREAD: threading.Thread | None = None


def _ensure_bg_loop() -> asyncio.AbstractEventLoop:
    global _BG_LOOP, _BG_THREAD
    with _LOOP_LOCK:
        if _BG_LOOP is not None and _BG_LOOP.is_running() and _BG_THREAD is not None and _BG_THREAD.is_alive():
            return _BG_LOOP
        ready = threading.Event()
        holder: list[asyncio.AbstractEventLoop] = []

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            holder.append(loop)
            ready.set()
            loop.run_forever()

        t = threading.Thread(target=_runner, name="fano-control-async-loop", daemon=True)
        t.start()
        ready.wait(timeout=5.0)
        _BG_LOOP = holder[0]
        _BG_THREAD = t
        return _BG_LOOP


def run_async(coro: Any, timeout: float = 45.0) -> Any:
    """Run an async coroutine safely from any synchronous Flask request thread."""
    bg_loop = _ensure_bg_loop()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None

    if running is bg_loop:
        raise RuntimeError("run_async called recursively from inside background event loop")

    fut = asyncio.run_coroutine_threadsafe(coro, bg_loop)
    return fut.result(timeout=timeout)
