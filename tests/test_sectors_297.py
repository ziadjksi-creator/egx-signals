"""2.97.0: the sector history only grows when a stock's sector or industry changes, and answers by day."""
from engine import sectors


def test_record_and_at(tmp_path):
    p = tmp_path / "s.json"
    assert sectors.record({"A.CA": {"sector": "Finance", "industry": "Banks"}, "B.CA": {}}, "2026-12-30", p) == 1
    assert sectors.record({"A.CA": {"sector": "Finance", "industry": "Banks"}}, "2026-12-31", p) == 0
    assert sectors.record({"A.CA": {"sector": "Finance", "industry": "Brokers"}}, "2027-02-01", p) == 1
    d = sectors.load(p)
    assert sectors.at("A.CA", "2027-01-15", d) == ("Finance", "Banks")
    assert sectors.at("A.CA", "2027-03-01", d) == ("Finance", "Brokers")
    assert sectors.at("A.CA", "2020-01-01", d) == ("Finance", "Banks")
    assert sectors.at("Z.CA", "2027-03-01", d) == (None, None)
