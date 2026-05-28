"""Cost monitoring and alerting for LLM spend — track by model, endpoint, and tenant."""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

COST_PER_1K: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 0.0025, "output": 0.010},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
    "claude-opus-4-7": {"input": 0.015, "output": 0.075},
}


@dataclass
class UsageRecord:
    model: str
    input_tokens: int
    output_tokens: int
    tenant_id: str = "default"
    endpoint: str = "chat"
    timestamp: float = field(default_factory=time.time)

    @property
    def cost_usd(self) -> float:
        rates = COST_PER_1K.get(self.model, {"input": 0.002, "output": 0.008})
        return (self.input_tokens / 1000) * rates["input"] + (
            self.output_tokens / 1000
        ) * rates["output"]


AlertFn = Callable[[str, float, float], None]


class CostMonitor:
    """
    Rolling cost tracker per tenant and model.
    Trigger alert callbacks when spend exceeds thresholds.
    """

    def __init__(self, alert_fn: AlertFn | None = None) -> None:
        self._records: list[UsageRecord] = []
        self._alert_fn = alert_fn
        self._thresholds: dict[str, float] = {}  # tenant_id → daily $ cap
        self._alerted: set[str] = set()

    def set_threshold(self, tenant_id: str, daily_cap_usd: float) -> None:
        self._thresholds[tenant_id] = daily_cap_usd

    def record(self, usage: UsageRecord) -> None:
        self._records.append(usage)
        if usage.tenant_id in self._thresholds:
            daily_spent = self.daily_spend(usage.tenant_id)
            cap = self._thresholds[usage.tenant_id]
            alert_key = f"{usage.tenant_id}:{int(time.time() // 86400)}"
            if daily_spent >= cap and alert_key not in self._alerted:
                self._alerted.add(alert_key)
                if self._alert_fn:
                    self._alert_fn(usage.tenant_id, daily_spent, cap)

    def daily_spend(self, tenant_id: str | None = None, window_hours: float = 24.0) -> float:
        cutoff = time.time() - window_hours * 3600
        records = [r for r in self._records if r.timestamp >= cutoff]
        if tenant_id:
            records = [r for r in records if r.tenant_id == tenant_id]
        return sum(r.cost_usd for r in records)

    def spend_by_model(self, window_hours: float = 24.0) -> dict[str, float]:
        cutoff = time.time() - window_hours * 3600
        by_model: dict[str, float] = defaultdict(float)
        for r in self._records:
            if r.timestamp >= cutoff:
                by_model[r.model] += r.cost_usd
        return dict(by_model)

    def spend_by_tenant(self, window_hours: float = 24.0) -> dict[str, float]:
        cutoff = time.time() - window_hours * 3600
        by_tenant: dict[str, float] = defaultdict(float)
        for r in self._records:
            if r.timestamp >= cutoff:
                by_tenant[r.tenant_id] += r.cost_usd
        return dict(by_tenant)
