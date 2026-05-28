import pytest
from patterns.circuit_breaker.breaker import CircuitBreaker, CircuitOpenError, State


async def ok_fn():
    return "success"


async def fail_fn():
    raise ValueError("upstream error")


@pytest.mark.asyncio
async def test_closed_allows_calls():
    cb = CircuitBreaker(failure_threshold=3)
    result = await cb.call(ok_fn)
    assert result == "success"
    assert cb.state == State.CLOSED


@pytest.mark.asyncio
async def test_opens_after_threshold():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout_s=999)
    for _ in range(3):
        with pytest.raises(ValueError):
            await cb.call(fail_fn)
    assert cb.state == State.OPEN


@pytest.mark.asyncio
async def test_open_raises_circuit_error():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=999)
    with pytest.raises(ValueError):
        await cb.call(fail_fn)
    with pytest.raises(CircuitOpenError):
        await cb.call(ok_fn)


@pytest.mark.asyncio
async def test_half_open_closes_on_success():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0, success_threshold=1)
    with pytest.raises(ValueError):
        await cb.call(fail_fn)
    # Force recovery timeout to pass
    cb._last_failure_time = 0
    result = await cb.call(ok_fn)
    assert result == "success"
    assert cb.state == State.CLOSED
