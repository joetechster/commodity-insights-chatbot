import json
import math
import os
import threading
import time
from datetime import date, datetime, timedelta

import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), "procurement_prices.csv")


def _parse_date(value: str) -> date:
    if value in (None, "", "today"):
        return datetime.utcnow().date()
    if value == "yesterday":
        return datetime.utcnow().date() - timedelta(days=1)
    try:
        return datetime.fromisoformat(value).date()
    except ValueError as exc:
        raise ValueError(f"Invalid date: {value}") from exc


def _date_range(start: date, end: date):
    if end < start:
        start, end = end, start
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def _ttl_cache(ttl_seconds: int = 60):
    def decorator(fn):
        cache = {}
        lock = threading.Lock()

        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            now = time.time()
            with lock:
                if key in cache:
                    cached_value, ts = cache[key]
                    if now - ts < ttl_seconds:
                        return cached_value
                value = fn(*args, **kwargs)
                cache[key] = (value, now)
                return value

        return wrapper

    return decorator


_COMMODITIES = {
    "wheat": {"currency": "USD", "unit": "USD/mt", "base": 245.0},
    "corn": {"currency": "USD", "unit": "USD/mt", "base": 182.0},
    "soybeans": {"currency": "USD", "unit": "USD/mt", "base": 415.0},
    "copper": {"currency": "USD", "unit": "USD/lb", "base": 4.05},
    "aluminum": {"currency": "USD", "unit": "USD/mt", "base": 2205.0},
    "steel": {"currency": "USD", "unit": "USD/mt", "base": 710.0},
}

_SYNONYMS = {
    "soya": "soybeans",
    "soy": "soybeans",
    "maize": "corn",
    "cu": "copper",
}


def resolve_commodity(name: str):
    if not name:
        return {"canonical": None, "notes": "No commodity provided"}
    key = name.strip().lower()
    canonical = _SYNONYMS.get(key, key)
    if canonical in _COMMODITIES:
        return {"canonical": canonical, "notes": "ok"}
    return {"canonical": canonical, "notes": "unknown commodity"}


def _market_price_for_date(commodity: str, target_date: date):
    info = _COMMODITIES.get(commodity)
    if not info:
        raise ValueError(f"Unsupported commodity: {commodity}")
    base = info["base"]
    day_index = target_date.toordinal()
    seasonal = 1.0 + 0.03 * math.sin(day_index / 15.0)
    drift = 1.0 + 0.0005 * (day_index % 30)
    price = base * seasonal * drift
    if price < 0:
        price = base
    return round(price, 2)


@_ttl_cache(ttl_seconds=60)
def get_market_price(commodity: str, date: str = "today"):
    target_date = _parse_date(date)
    price = _market_price_for_date(commodity, target_date)
    info = _COMMODITIES.get(commodity, {"currency": "USD", "unit": "USD/unit"})
    return {
        "commodity": commodity,
        "price": price,
        "currency": info["currency"],
        "unit": info["unit"],
        "as_of": target_date.isoformat(),
        "source": "mock_market",
    }


def get_price_history(commodity: str, start_date: str, end_date: str):
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    points = []
    for day in _date_range(start, end):
        points.append({"date": day.isoformat(), "price": _market_price_for_date(commodity, day)})
    info = _COMMODITIES.get(commodity, {"currency": "USD", "unit": "USD/unit"})
    return {
        "commodity": commodity,
        "points": points,
        "currency": info["currency"],
        "unit": info["unit"],
        "source": "mock_market",
    }


def _load_procurement():
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame(columns=["date", "commodity", "price", "currency", "unit", "volume"])
    df = pd.read_csv(DATA_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def get_procurement_stats(commodity: str, start_date: str, end_date: str):
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    df = _load_procurement()
    if df.empty:
        return {"avg_procurement_price": None, "currency": None, "unit": None, "records": 0}
    mask = (df["commodity"].str.lower() == commodity.lower()) & (df["date"] >= start) & (df["date"] <= end)
    subset = df.loc[mask]
    if subset.empty:
        return {"avg_procurement_price": None, "currency": None, "unit": None, "records": 0}
    avg_price = round(float(subset["price"].mean()), 2)
    currency = subset["currency"].iloc[0]
    unit = subset["unit"].iloc[0]
    return {
        "avg_procurement_price": avg_price,
        "currency": currency,
        "unit": unit,
        "records": int(subset.shape[0]),
    }


def compare_procurement_vs_market(commodity: str, start_date: str, end_date: str):
    procurement = get_procurement_stats(commodity, start_date, end_date)
    market_history = get_price_history(commodity, start_date, end_date)
    points = market_history["points"]
    if not points or procurement["avg_procurement_price"] is None:
        return {
            "variance_pct": None,
            "market_price": None,
            "procurement_avg": procurement["avg_procurement_price"],
            "currency": procurement.get("currency"),
            "unit": procurement.get("unit"),
            "interpretation": "insufficient data",
        }
    market_avg = sum(p["price"] for p in points) / len(points)
    market_avg = round(market_avg, 2)
    procurement_avg = procurement["avg_procurement_price"]
    variance_pct = round(((procurement_avg - market_avg) / market_avg) * 100.0, 2)
    interpretation = "procurement above market" if variance_pct > 0 else "procurement below market"
    return {
        "variance_pct": variance_pct,
        "market_price": market_avg,
        "procurement_avg": procurement_avg,
        "currency": procurement.get("currency") or market_history.get("currency"),
        "unit": procurement.get("unit") or market_history.get("unit"),
        "interpretation": interpretation,
    }


@_ttl_cache(ttl_seconds=60)
def get_news(commodity: str, window_days: int = 7):
    today = datetime.utcnow().date()
    items = [
        {
            "title": f"{commodity.title()} logistics disruptions tighten near-term supply",
            "source": "MockWire",
            "published_at": (today - timedelta(days=2)).isoformat(),
            "url": "https://example.com/mockwire",
        },
        {
            "title": f"Weather shifts alter {commodity} yield outlook",
            "source": "MockDaily",
            "published_at": (today - timedelta(days=4)).isoformat(),
            "url": "https://example.com/mockdaily",
        },
    ]
    summary = f"Mock coverage highlights supply logistics and yield outlook affecting {commodity}."
    return {"items": items[: max(1, min(len(items), 5))], "summary": summary}


def forecast_price(commodity: str, horizon_days: int = 30):
    today = datetime.utcnow().date()
    base = _market_price_for_date(commodity, today)
    slope = 0.0015 if commodity in ("copper", "aluminum", "steel") else 0.0008
    points = []
    for i in range(horizon_days + 1):
        day = today + timedelta(days=i)
        price = base * (1 + slope * i)
        points.append({"date": day.isoformat(), "price": round(price, 2)})
    return {
        "forecast_points": points,
        "confidence": "medium",
        "method": "mock_trend",
        "assumptions": "stable demand; no major shocks",
    }


def scenario_impact(commodity: str, pct_change: float, baseline_volume: float = None):
    current = get_market_price(commodity, date="today")
    price = current["price"]
    pct = pct_change / 100.0
    if baseline_volume is None:
        delta_cost = round(price * pct, 2)
        notes = "delta_cost is per-unit based on current market price"
    else:
        delta_cost = round(price * pct * baseline_volume, 2)
        notes = "delta_cost uses provided baseline_volume"
    return {"delta_cost": delta_cost, "notes": notes}


TOOL_REGISTRY = {
    "resolve_commodity": resolve_commodity,
    "get_market_price": get_market_price,
    "get_price_history": get_price_history,
    "get_procurement_stats": get_procurement_stats,
    "compare_procurement_vs_market": compare_procurement_vs_market,
    "get_news": get_news,
    "forecast_price": forecast_price,
    "scenario_impact": scenario_impact,
}


def tool_schemas():
    return [
        {
            "type": "function",
            "function": {
                "name": "resolve_commodity",
                "description": "Resolve commodity names and synonyms to a canonical commodity.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_market_price",
                "description": "Get a market price for a commodity on a given date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "date": {"type": "string"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_price_history",
                "description": "Get a time series of market prices for a commodity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                    },
                    "required": ["commodity", "start_date", "end_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_procurement_stats",
                "description": "Compute procurement average price and record count from procurement data.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                    },
                    "required": ["commodity", "start_date", "end_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_procurement_vs_market",
                "description": "Compare procurement average to market average over a date range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                    },
                    "required": ["commodity", "start_date", "end_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_news",
                "description": "Get recent news items for a commodity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "window_days": {"type": "integer"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "forecast_price",
                "description": "Forecast commodity price over a future horizon.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "horizon_days": {"type": "integer"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "scenario_impact",
                "description": "Estimate cost impact for a percent change in price.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "pct_change": {"type": "number"},
                        "baseline_volume": {"type": "number"},
                    },
                    "required": ["commodity", "pct_change"],
                },
            },
        },
    ]


def run_tool(name: str, arguments: dict):
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    fn = TOOL_REGISTRY[name]
    return fn(**arguments)


def stringify_tool_result(result: dict):
    return json.dumps(result, ensure_ascii=True)
