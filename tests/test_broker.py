from rhagent.broker import MockBroker


def test_mock_broker_reports_position_values_and_symbols():
    broker = MockBroker(positions={"AAPL": 180})
    account = broker.get_account()
    assert account.position_values == {"AAPL": 180}
    assert account.positions == frozenset({"AAPL"})


def test_provisional_adapter_refuses_direct_submission():
    import pytest

    from rhagent.broker import McpBroker
    from rhagent.guardrails import Order

    broker = McpBroker(None)
    with pytest.raises(ValueError, match="disabled"):
        broker.place_order(Order("AAPL", "buy", 100))


def test_adapter_cannot_open_a_raw_session_or_guess_account_and_quote_mappings():
    import pytest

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

    broker = MockBroker()
    order = Order("AAA", "buy", 200)
    monkeypatch.setattr(broker, "place_order", lambda _: Fill("AAA", "buy", 200, "filled", "abc"))
    receipt = broker.submit_order(order, "test")
    assert receipt.broker_order_id == "abc"
    assert broker.lookup_order("test") == receipt
