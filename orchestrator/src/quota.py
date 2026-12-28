"""QuotaAllocator — per-module LLM budget tracking and alerting.

Subscribes to llm.request.completed events, tracks spend per module,
and publishes system.budget.warning when a module crosses its alert threshold.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from shared.logging import get_logger
from shared.models import Event

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import EventBusInterface

logger = get_logger("orchestrator", "quota")


class QuotaAllocator:
    """Tracks per-module LLM spend against a configured daily budget."""

    def __init__(self, config: Config, event_bus: EventBusInterface) -> None:
        self._config = config
        self._event_bus = event_bus

        daily_budget: float = config.get("quotas.daily_budget_usd", 0.0)
        weights: dict[str, int] = config.get("quotas.per_module_weights", {})
        alert_pct: float = config.get("quotas.alert_at_percent", 80)

        total_weight = sum(weights.values()) or 1
        self._budgets: dict[str, float] = {mod: daily_budget * (w / total_weight) for mod, w in weights.items()}
        self._alert_threshold: float = alert_pct / 100.0
        self._spend: dict[str, float] = {mod: 0.0 for mod in weights}
        self._warned: set[str] = set()

    async def initialize(self) -> None:
        """Subscribe to LLM completion events to track spend."""
        self._event_bus.subscribe("llm.request.completed", self._on_llm_request)
        logger.info("Quota: initialized", budgets=self._budgets, alert_threshold=self._alert_threshold)

    def get_remaining(self, module: str) -> float:
        """Return remaining budget in USD for this module today."""
        budget = self._budgets.get(module, 0.0)
        spent = self._spend.get(module, 0.0)
        return max(budget - spent, 0.0)

    def is_within_budget(self, module: str) -> bool:
        """True if module hasn't exceeded its daily allocation."""
        if module not in self._budgets:
            return False
        return self.get_remaining(module) > 0.0

    def get_all_remaining(self) -> dict[str, float]:
        """Return remaining budget for all tracked modules."""
        return {mod: self.get_remaining(mod) for mod in self._budgets}

    def get_all_spend(self) -> dict[str, float]:
        """Return total spend for all tracked modules."""
        return dict(self._spend)

    async def _on_llm_request(self, event: Event) -> None:
        """Track spend per module. Publish system.budget.warning at alert threshold."""
        module = event.payload.get("module")
        cost = event.payload.get("cost_usd", event.payload.get("estimated_cost_usd", 0.0))

        if module is None or cost <= 0:
            return

        if module not in self._spend:
            self._spend[module] = 0.0

        self._spend[module] += cost
        logger.debug("Quota: spend tracked", module=module, cost_usd=cost, spent_usd=self._spend[module])
        budget = self._budgets.get(module, 0.0)
        if budget <= 0:
            return

        spent_fraction = self._spend[module] / budget
        if spent_fraction >= self._alert_threshold and module not in self._warned:
            self._warned.add(module)
            logger.warning("Quota: budget warning threshold crossed", module=module, spent_usd=self._spend[module], budget_usd=budget, percent_used=round(spent_fraction * 100, 1))
            warning_event = Event(
                topic="system.budget.warning",
                timestamp=datetime.now(timezone.utc),
                source="orchestrator.quota",
                payload={"module": module, "spent_usd": self._spend[module], "budget_usd": budget, "percent_used": round(spent_fraction * 100, 1)},
                correlation_id=event.correlation_id,
            )
            await self._event_bus.publish(warning_event)


@dataclass(frozen=True)
class AccountSpec:
    account_id: str
    family: str
    binary: str
    home: str
    tier: str = "primary"
    weekly_token_budget: int = 0
    five_hour_token_budget: int = 0


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    account: AccountSpec
    estimated_tokens: int


class SubscriptionPoolGovernor:
    """Serialize admission and settlement. Open calls count until settled."""

    def __init__(self, accounts, *, default_call_token_estimate=4000, burst_factor=2.5,
                 standby_probe_seconds=86400, clock=time.monotonic, setting_getter=None):
        self._accounts = deque(accounts)
        self._history = {a.account_id: deque() for a in self._accounts}
        if len(self._history) != len(self._accounts):
            raise ValueError("Duplicate account id")
        if any(a.tier not in ("primary", "standby") for a in self._accounts):
            raise ValueError("Invalid account tier")
        self._default = default_call_token_estimate
        self._burst = burst_factor
        self._probe = standby_probe_seconds
        self._clock = clock
        self._get = setting_getter or (lambda key: None)
        self._cooldown: dict[str, float] = {}
        self._open: dict[str, Reservation] = {}
        self._lock = Lock()

    def _ceilings(self, account):
        pct = self._get(f"quotas.account.{account.account_id}.weekly_allowance_pct")
        if pct is None:
            pct = self._get("quotas.weekly_allowance_pct")
        fraction = 0.9 if pct is None else min(0.99, max(0, float(pct) / 100))
        weekly = fraction * account.weekly_token_budget
        return weekly, min(0.98 * account.five_hour_token_budget, weekly * (5 / 168) * self._burst)

    def reserve(self, family: str, estimated_tokens: int | None = None) -> Reservation | None:
        estimate = self._default if estimated_tokens is None else estimated_tokens
        if type(estimate) is not int or estimate <= 0:
            raise ValueError("Expected positive token estimate")
        with self._lock:
            now = self._clock()
            eligible = []
            for account in self._accounts:
                key = account.account_id
                if account.family != family or now < self._cooldown.get(key, now):
                    continue
                weekly, short = self._ceilings(account)
                history = self._history[key]
                while history and history[0][0] <= now - 168 * 3600:
                    history.popleft()
                pending = sum(r.estimated_tokens for r in self._open.values()
                              if r.account.account_id == key)
                spent = pending + sum(tokens for _, tokens in history)
                recent = pending + sum(tokens for t, tokens in history if t > now - 5 * 3600)
                if spent + estimate <= weekly and recent + estimate <= short:
                    eligible.append((account.tier, spent / weekly, account))
            if not eligible:
                return None
            # Stable minimum and moving the winner last rotate equal utilization.
            account = min(eligible, key=lambda item: item[:2])[2]
            self._accounts.remove(account)
            self._accounts.append(account)
            reservation = Reservation(uuid4().hex, account, estimate)
            self._open[reservation.reservation_id] = reservation
            return reservation

    def settle(self, reservation_id: str, *, actual_tokens: int | None, status: str) -> int:
        """Charge exact usage or retain the estimate unless launch/refusal was free."""
        with self._lock:
            if reservation_id not in self._open:
                raise ValueError("Unknown or settled reservation")
            reservation = self._open[reservation_id]
            account = reservation.account
            now = self._clock()
            if status in ("limited", "unspent"):
                if actual_tokens:
                    raise ValueError("Unspent call with usage")
                charge = 0
                if status == "limited":
                    delay = self._probe if account.tier == "standby" else 300
                    self._cooldown[account.account_id] = now + delay
            elif status == "exact" and type(actual_tokens) is int and actual_tokens > 0:
                charge = actual_tokens
            elif status == "estimate" and actual_tokens in (None, 0):
                charge = reservation.estimated_tokens
            else:
                raise ValueError("Invalid settlement")
            if charge:
                self._history[account.account_id].append((now, charge))
            del self._open[reservation_id]
            return charge
