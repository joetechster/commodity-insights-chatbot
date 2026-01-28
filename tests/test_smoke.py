import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "capture.json"
DATA_DIR = Path(__file__).parent / "fixtures" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ["CRAWLER_FIXTURE"] = str(FIXTURE_PATH)
os.environ["CRAWLER_ALLOW_LIVE"] = "0"
os.environ["DATA_DIR"] = str(DATA_DIR)

from fastapi.testclient import TestClient

import crawler

_dataset = crawler.load_dataset(fixture_path=str(FIXTURE_PATH), allow_live=False)
crawler.write_dataset_csv(_dataset, str(DATA_DIR))

import tools
from agent import Agent
from server import app


def test_crawler_parse_fixture():
    dataset = crawler.load_dataset(fixture_path=str(FIXTURE_PATH), allow_live=False)
    assert not dataset["market"].empty
    assert not dataset["procurement"].empty
    assert "wheat" in dataset["commodities"]


def test_tools_smoke():
    commodities = tools.list_commodities()
    assert "wheat" in commodities["commodities"]

    resolved = tools.resolve_commodity("wheat")
    assert resolved["canonical"] == "wheat"

    market = tools.get_market_price("wheat", date="latest")
    assert isinstance(market["price"], float)

    procurement = tools.get_procurement_price("wheat", date="latest")
    assert isinstance(procurement["price"], float)

    history = tools.get_price_history("wheat", "market", "2026-01-20", "2026-01-22")
    assert len(history["points"]) == 3

    trend = tools.trend_analysis("wheat", series="market", window_days=7)
    assert trend["direction"] in ("up", "down", "flat")

    comparison = tools.compare_procurement_vs_market("wheat", date="latest")
    assert comparison["variance_pct"] is not None

    variance = tools.variance_over_time("wheat", "2026-01-20", "2026-01-28")
    assert variance["points"]
    assert isinstance(variance["avg_variance_pct"], float)

    avg_proc = tools.avg_procurement_cost_this_month("wheat", "2026-01")
    assert avg_proc["records"] > 0
    assert isinstance(avg_proc["avg"], float)

    ranking = tools.cross_commodity_ranking("2026-01", series="market")
    assert ranking["ranking"]

    forecast = tools.forecast_price("wheat", horizon_days=7, series="market")
    assert len(forecast["forecast_points"]) == 7

    scenario = tools.scenario_impact("wheat", pct_change=10, baseline_volume=100)
    assert isinstance(scenario["delta_cost"], float)

    summary = tools.management_summary("wheat")
    assert summary["bullets"]

    news = tools.get_news("wheat")
    assert "available" in news


def test_single_commodity_enforcement():
    agent = Agent()
    allowed = tools.extract_commodity_mentions("price of wheat", ["wheat", "sugar"])
    ok, error = agent._validate_tool_call("get_market_price", {"commodity": "sugar"}, allowed)
    assert not ok
    assert error["error"] == "commodity_not_allowed"


def test_api_smoke(monkeypatch):
    def fake_chat(session_id, message, sessions):
        return {
            "session_id": session_id,
            "answer_text": "Mock answer",
            "follow_ups": ["Mock follow-up"],
            "tool_trace": [],
            "data_timestamp": "2026-01-28T10:00:00Z",
        }

    import server

    monkeypatch.setattr(server.agent, "chat", fake_chat)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    response = client.post("/chat", json={"session_id": "t1", "message": "hi"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer_text"] == "Mock answer"
    assert payload["follow_ups"] == ["Mock follow-up"]

