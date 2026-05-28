import pytest
from monitoring.cost_monitor import CostMonitor, UsageRecord


def make_record(model: str = "gpt-4o-mini", tenant: str = "t1",
                input_tokens: int = 1000, output_tokens: int = 500):
    return UsageRecord(model=model, input_tokens=input_tokens,
                       output_tokens=output_tokens, tenant_id=tenant)


def test_daily_spend_accumulates():
    monitor = CostMonitor()
    monitor.record(make_record())
    monitor.record(make_record())
    assert monitor.daily_spend() > 0


def test_spend_by_tenant():
    monitor = CostMonitor()
    monitor.record(make_record(tenant="alice"))
    monitor.record(make_record(tenant="bob"))
    by_tenant = monitor.spend_by_tenant()
    assert "alice" in by_tenant
    assert "bob" in by_tenant


def test_alert_fires_on_threshold():
    alerts = []
    monitor = CostMonitor(alert_fn=lambda tid, spent, cap: alerts.append((tid, spent, cap)))
    monitor.set_threshold("t1", 0.0001)  # very low cap — will trigger
    monitor.record(make_record(input_tokens=10000, output_tokens=5000))
    assert len(alerts) > 0
    assert alerts[0][0] == "t1"


def test_alert_fires_only_once_per_day():
    alerts = []
    monitor = CostMonitor(alert_fn=lambda tid, s, c: alerts.append(tid))
    monitor.set_threshold("t1", 0.0001)
    for _ in range(5):
        monitor.record(make_record(input_tokens=10000, output_tokens=5000))
    assert len(alerts) == 1
