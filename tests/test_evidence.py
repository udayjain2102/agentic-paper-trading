import pytest

from rhagent.bar_lock import EvidenceError, dated_frame
from rhagent.paper_account import AccountState


@pytest.mark.parametrize("csv", [
    "date,date,close\n2026-12-11,2026-12-10,100\n",
    "date,close,close\n2026-12-11,110,100\n",
    "date,close\n2026-12-11,110\n2026-12-14,100,garbage\n",
    "date,close,volume\n2026-12-11,100\n",
    "date,close\n2026-12-11,100\x00junk\n",
])
def test_ambiguous_csv_cannot_reach_planning_or_scoring(tmp_path, csv):
    path = tmp_path / "AAA.csv"
    path.write_text(csv)
    with pytest.raises(EvidenceError):
        dated_frame(path, ["close"])


def test_duplicate_json_key_does_not_silently_increase_buying_power(tmp_path):
    path = tmp_path / "account.json"
    path.write_text('{"cash_usd":1,"cash_usd":999,"realized_pnl_today_usd":0,'
                    '"positions":{},"date":"2026-12-11"}')
    with pytest.raises(ValueError):
        AccountState.load(path)


@pytest.mark.parametrize("token", ["1.1", "0.5", "-2", "1e-999", "1.00000000000000001", "True"])
def test_frozen_targets_are_validated_before_float_rounding(tmp_path, token):
    path = tmp_path / "pos_AAA.csv"
    path.write_text(f"date,pos,status\n2026-12-11,{token},ok\n")
    with pytest.raises(EvidenceError, match="pos_AAA.csv"):
        dated_frame(path, ["pos", "status"])
