from fastapi.testclient import TestClient

import tools
from server import app


def test_tools_smoke():
    resolved = tools.resolve_commodity("wheat")
    assert resolved["canonical"] == "wheat"

    market = tools.get_market_price("wheat", date="today")
    assert market["commodity"] == "wheat"
    assert isinstance(market["price"], float)

    history = tools.get_price_history("wheat", "2026-01-01", "2026-01-03")
    assert len(history["points"]) == 3

    stats = tools.get_procurement_stats("wheat", "2025-12-01", "2026-01-31")
    assert stats["records"] > 0
    assert stats["avg_procurement_price"] is not None

    comparison = tools.compare_procurement_vs_market("wheat", "2025-12-01", "2026-01-31")
    assert comparison["variance_pct"] is not None

    news = tools.get_news("wheat", window_days=7)
    assert news["items"]

    forecast = tools.forecast_price("wheat", horizon_days=7)
    assert len(forecast["forecast_points"]) == 8

    scenario = tools.scenario_impact("wheat", pct_change=10, baseline_volume=100)
    assert scenario["delta_cost"] is not None


def test_api_smoke(monkeypatch):
    def fake_chat(session_id, message, sessions):
        return {
            "session_id": session_id,
            "answer_text": "Mock answer",
            "follow_ups": ["Mock follow-up"],
            "tool_trace": [],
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
