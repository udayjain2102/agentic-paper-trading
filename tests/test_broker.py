import pytest

from rhagent.broker import MockBroker


def test_mock_broker_reports_position_values_and_symbols():
    broker = MockBroker(positions={"AAPL": 180})
    account = broker.get_account()
    assert account.position_values == {"AAPL": 180}
    assert account.positions == frozenset({"AAPL"})


def test_provisional_adapter_refuses_direct_submission():
    from rhagent.broker import McpBroker
    from rhagent.guardrails import Order

    broker = McpBroker(None)
    with pytest.raises(ValueError, match="disabled"):
        broker.place_order(Order("AAPL", "buy", 100))


def test_adapter_cannot_open_a_raw_session_or_guess_account_and_quote_mappings():
    from rhagent.broker import McpBroker

    with pytest.raises(ValueError, match="unverified"):
        McpBroker(object())
    with pytest.raises(ValueError, match="unverified"):
        McpBroker().get_account()
    with pytest.raises(ValueError, match="unverified"):
        McpBroker().get_quote("AAA")


def test_mock_swing_receipt_retains_the_broker_order_id(monkeypatch):
    from rhagent.broker import Fill
    from rhagent.guardrails import Order

    broker = MockBroker(quotes={"AAA": 100}, fill_session="2026-12-10")
    order = Order("AAA", "buy", 200)
    monkeypatch.setattr(broker, "place_order", lambda _: Fill("AAA", "buy", 200, "filled", "abc"))
    receipt = broker.submit_order(broker.price(order), "test")
    assert receipt.broker_order_id == "abc"
    assert broker.lookup_order("test") == receipt


@pytest.mark.parametrize("quote,session", [(0, "2026-12-10"), (float("nan"), "2026-12-10"), (100, None)])
@pytest.mark.parametrize("quantity", [None, 2.0])
def test_an_order_the_mock_could_never_fill_has_no_price(quote, session, quantity):
    from rhagent.guardrails import Order

    broker = MockBroker(quotes={"AAA": quote}, fill_session=session)
    with pytest.raises(ValueError, match="no simulated price, shares or session"):
        broker.price(Order("AAA", "buy" if quantity is None else "sell", 200, quantity))


def test_a_new_mock_keeps_the_time_its_caller_supplies():
    from datetime import datetime, timedelta, timezone

    times = [datetime(2026, 12, 10, 15, tzinfo=timezone.utc) + timedelta(seconds=s) for s in range(3)]
    clock = iter(times).__next__
    assert [MockBroker(clock=clock).get_swing_account().as_of for _ in times] == times
    assert MockBroker(fill_session="2026-12-10").get_swing_account().as_of is None


def test_simulated_cancellation_uses_broker_spelling_and_retains_executions():
    from rhagent.broker import Execution, OrderSnapshot

    broker = MockBroker()
    executions = (Execution("e1", "2026-12-10", 0.4, 100.0),)
    broker._orders["k"] = OrderSnapshot(
        "k", "b1", "partially_filled", 0.4, broker.get_swing_identity(),
        "AAA", "buy", 250.0, 2.5, 100.0, executions)
    broker.cancel_simulated("k", "b1")
    cancelled = broker.lookup_order("k")
    assert cancelled.status == "cancelled"
    assert cancelled.filled_quantity == 0.4 and cancelled.executions == executions
    assert cancelled.approval_id is None and cancelled.approval_status is None
    with pytest.raises(ValueError, match="cannot confirm"):
        broker.cancel_simulated("k", "b1")
    broker._orders["p"] = OrderSnapshot(
        "p", "b2", "pending_cancelled", 0.0, broker.get_swing_identity(),
        "AAA", "buy", 250.0, 2.5, 100.0, ())
    with pytest.raises(ValueError, match="cannot confirm"):
        broker.cancel_simulated("p", "b2")


def test_the_mock_never_reports_more_shares_than_the_holding_is_worth():
    for value, quote in ((100.00006, 100), (999.9999996, 1)):
        broker = MockBroker(positions={"AAPL": value}, quotes={"AAPL": quote}, total_position_value_usd=value)
        with pytest.raises(ValueError, match="six decimals"):
            broker.get_swing_account()
