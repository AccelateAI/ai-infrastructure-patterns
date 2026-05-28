"""
Circuit breaker for LLM API calls — fail fast when the upstream is unhealthy.

States:
  CLOSED   → normal operation, requests pass through
  OPEN     → upstream is down, requests fail immediately without calling the API
  HALF_OPEN → after recovery_timeout, allow one probe request through

This prevents cascading failures when OpenAI/Anthropic has an outage:
instead of queuing thousands of requests that will all timeout,
the circuit breaks and returns a clear error immediately.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Awaitable, TypeVar

T = TypeVar("T")


class State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5        # failures before opening
    recovery_timeout_s: float = 60.0  # seconds before attempting recovery
    success_threshold: int = 2        # successes in HALF_OPEN before closing

    _state: State = field(default=State.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _success_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)

    @property
    def state(self) -> State:
        if self._state == State.OPEN:
            if time.monotonic() - self._last_failure_time >= self.recovery_timeout_s:
                self._state = State.HALF_OPEN
                self._success_count = 0
        return self._state

    def _on_success(self) -> None:
        self._failure_count = 0
        if self._state == State.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.success_threshold:
                self._state = State.CLOSED

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.failure_threshold or self._state == State.HALF_OPEN:
            self._state = State.OPEN

    async def call(self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any) -> T:
        if self.state == State.OPEN:
            raise CircuitOpenError(
                f"Circuit breaker OPEN — upstream unhealthy. "
                f"Retry in {self.recovery_timeout_s:.0f}s."
            )
        try:
            result = await fn(*args, **kwargs)
            self._on_success()
            return result
        except Exception as exc:
            self._on_failure()
            raise


class CircuitOpenError(Exception):
    """Raised when the circuit is open — do not retry immediately."""
