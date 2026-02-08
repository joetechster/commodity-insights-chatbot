import json
import logging
import os
import re
import threading
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from env import load_env

logger = logging.getLogger("commodity_bot.tools")

load_env()

CACHE_TTL_SECONDS = int(os.getenv("DATA_CACHE_TTL_SECONDS", "300"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
MARKET_CSV = os.path.join(DATA_DIR, "market_prices.csv")
PROCUREMENT_CSV = os.path.join(DATA_DIR, "procurement_prices.csv")
META_JSON = os.path.join(DATA_DIR, "meta.json")
NEWS_JSON = os.path.join(DATA_DIR, "news.json")
FX_CSV = os.path.join(DATA_DIR, "fx_rates.csv")

FX_ALLOW_LIVE = os.getenv("FX_ALLOW_LIVE", "1").strip().lower() in {"1", "true", "yes", "y"}
FX_API_PROVIDER = os.getenv("FX_API_PROVIDER", "frankfurter").strip().lower()
FX_API_URL = os.getenv("FX_API_URL", "https://api.frankfurter.app").rstrip("/")
FX_API_TIMEOUT = float(os.getenv("FX_API_TIMEOUT", "10"))
FX_FALLBACK_PROVIDER = os.getenv("FX_FALLBACK_PROVIDER", "fxratesapi").strip().lower()
FX_FALLBACK_URL = os.getenv("FX_FALLBACK_URL", "https://api.fxratesapi.com").rstrip("/")

_DATA_CACHE: Dict[str, Any] = {"dataset": None, "ts": 0.0}
_CACHE_LOCK = threading.Lock()
_FX_LIVE_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_FX_UNSUPPORTED_PAIRS: set = set()

_SYNONYMS = {
    "soya": "soybeans",
    "soy": "soybeans",
    "maize": "corn",
    "cu": "copper",
    "aluminium": "aluminum",
}
_PROCUREMENT_FIXED_PRICES = {
    "aluminum": {"price": 2400.0, "currency": "USD", "unit": "USD/tonne"},
}


def warm_cache() -> None:
    logger.info("warm_cache.start")
    try:
        dataset = _get_dataset(force_refresh=True)
        logger.info(build_source_report(dataset))
    except Exception:
        logger.exception("warm_cache failed")
    logger.info("warm_cache.done")


def get_data_timestamp() -> Optional[str]:
    logger.debug("get_data_timestamp")
    dataset = _get_dataset()
    return dataset.get("meta", {}).get("captured_at")


def list_commodities(force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("list_commodities force_refresh=%s", force_refresh)
    dataset = _get_dataset(force_refresh=force_refresh)
    commodities = dataset.get("commodities", [])
    notes = "ok" if commodities else "no commodities detected from source"
    return {"commodities": commodities, "notes": notes}


def resolve_commodity(name: str, force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("resolve_commodity name=%s force_refresh=%s", name, force_refresh)
    dataset = _get_dataset(force_refresh=force_refresh)
    commodities = dataset.get("commodities", [])
    canonical = _canonicalize_commodity(name)
    matches = []
    if canonical in commodities:
        matches = [canonical]
    else:
        matches = [c for c in commodities if canonical and canonical in c]
    notes = "ok" if canonical in commodities else "unknown commodity"
    return {"canonical": canonical, "matches": matches, "notes": notes}


def get_market_price(commodity: str, date: str = "latest", force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("get_market_price commodity=%s date=%s force_refresh=%s", commodity, date, force_refresh)
    dataset = _get_dataset(force_refresh=force_refresh)
    df = dataset["market"]
    return _get_price_from_series(df, commodity, date, source="price-teal-gamma")


def get_procurement_price(commodity: str, date: str = "latest", force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("get_procurement_price commodity=%s date=%s force_refresh=%s", commodity, date, force_refresh)
    dataset = _get_dataset(force_refresh=force_refresh)
    df = dataset["procurement"]
    return _get_price_from_series(df, commodity, date, source="price-teal-gamma")


def get_price_history(
    commodity: str,
    series: str,
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "get_price_history commodity=%s series=%s start=%s end=%s force_refresh=%s",
        commodity,
        series,
        start_date,
        end_date,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    df = _select_series(dataset, series)
    canonical = _canonicalize_commodity(commodity)
    available_dates = sorted(df[df["commodity"] == canonical]["date"].unique().tolist())
    start, end, note = _resolve_range(start_date, end_date, available_dates)
    if start is None or end is None:
        return {"points": [], "currency": None, "unit": None, "notes": "invalid date"}
    subset = df[(df["commodity"] == canonical) & (df["date"] >= start) & (df["date"] <= end)]
    points = [
        {"date": row["date"].isoformat(), "price": float(row["price"])}
        for _, row in subset.sort_values("date").iterrows()
    ]
    currency, unit = _series_metadata(subset)
    return {
        "points": points,
        "currency": currency,
        "unit": unit,
        "resolved_start_date": start.isoformat(),
        "resolved_end_date": end.isoformat(),
        "notes": note,
    }


def trend_analysis(
    commodity: str,
    series: str = "market",
    window_days: int = 30,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "trend_analysis commodity=%s series=%s window_days=%s force_refresh=%s",
        commodity,
        series,
        window_days,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    df = _select_series(dataset, series)
    canonical = _canonicalize_commodity(commodity)
    df = df[df["commodity"] == canonical]
    if df.empty:
        return {
            "direction": None,
            "pct_change": None,
            "start_price": None,
            "end_price": None,
            "window": window_days,
            "notes": "no data",
        }
    df = df.sort_values("date")
    end_date = df["date"].max()
    start_date = end_date - timedelta(days=window_days)
    window = df[df["date"] >= start_date]
    if window.empty:
        window = df.tail(2)
    start_price = float(window.iloc[0]["price"])
    end_price = float(window.iloc[-1]["price"])
    pct_change = _pct_change(start_price, end_price)
    direction = _direction_from_pct(pct_change)
    return {
        "direction": direction,
        "pct_change": pct_change,
        "start_price": start_price,
        "end_price": end_price,
        "window": window_days,
    }


def compare_procurement_vs_market(
    commodity: str,
    date: str = "latest",
    force_refresh: bool = False,
    fx_rate: Optional[float] = None,
    fx_base: Optional[str] = None,
    fx_quote: Optional[str] = None,
) -> Dict[str, Any]:
    logger.debug(
        "compare_procurement_vs_market commodity=%s date=%s force_refresh=%s",
        commodity,
        date,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    market = dataset["market"]
    procurement = dataset["procurement"]
    canonical = _canonicalize_commodity(commodity)

    if market.empty or procurement.empty:
        return {
            "variance_pct": None,
            "market_price": None,
            "procurement_price": None,
            "interpretation": "insufficient data",
        }

    market_df = market[market["commodity"] == canonical]
    procurement_df = procurement[procurement["commodity"] == canonical]

    if market_df.empty or procurement_df.empty:
        return {
            "variance_pct": None,
            "market_price": None,
            "procurement_price": None,
            "interpretation": "insufficient data",
        }

    common_dates = sorted(set(market_df["date"]).intersection(set(procurement_df["date"])))
    if not common_dates:
        return {
            "variance_pct": None,
            "market_price": None,
            "procurement_price": None,
            "interpretation": "no overlapping dates",
        }

    if date in (None, "", "latest", "today"):
        target_date = max(common_dates)
        note = "latest available"
    else:
        parsed = _parse_date(date)
        if parsed is None:
            return {
                "variance_pct": None,
                "market_price": None,
                "procurement_price": None,
                "interpretation": "invalid date",
            }
        if parsed in common_dates:
            target_date = parsed
            note = "exact"
        else:
            target_date = min(common_dates, key=lambda d: abs((d - parsed).days))
            note = "nearest available"

    market_row = market_df[market_df["date"] == target_date]
    procurement_row = procurement_df[procurement_df["date"] == target_date]

    if market_row.empty or procurement_row.empty:
        return {
            "variance_pct": None,
            "market_price": None,
            "procurement_price": None,
            "interpretation": "date not available",
        }

    market_price_raw = float(market_row.iloc[-1]["price"])
    procurement_price_raw = float(procurement_row.iloc[-1]["price"])
    market_currency_raw, market_unit_raw = _series_metadata(market_row)
    procurement_currency_raw, procurement_unit_raw = _series_metadata(procurement_row)

    market_meta, market_err = _normalize_price_metadata(
        market_price_raw,
        market_currency_raw,
        market_unit_raw,
    )
    procurement_meta, procurement_err = _normalize_price_metadata(
        procurement_price_raw,
        procurement_currency_raw,
        procurement_unit_raw,
    )
    if market_err or procurement_err or market_meta is None or procurement_meta is None:
        return {
            "variance_pct": None,
            "market_price": market_price_raw,
            "procurement_price": procurement_price_raw,
            "market_currency": market_currency_raw,
            "market_unit": market_unit_raw,
            "procurement_currency": procurement_currency_raw,
            "procurement_unit": procurement_unit_raw,
            "interpretation": market_err or procurement_err or "invalid price metadata",
            "as_of": target_date.isoformat(),
            "notes": note,
            "comparable": False,
        }

    market_price = market_meta["price"]
    procurement_price = procurement_meta["price"]
    market_currency = market_meta["currency"]
    market_unit = market_meta["unit"]
    procurement_currency = procurement_meta["currency"]
    procurement_unit = procurement_meta["unit"]

    converted_price, unit_factor = _convert_price_per_unit(
        market_price,
        market_meta["measure_unit"],
        procurement_meta["measure_unit"],
    )
    if converted_price is None:
        return {
            "variance_pct": None,
            "market_price": market_price,
            "procurement_price": procurement_price,
            "market_currency": market_currency,
            "market_unit": market_unit,
            "procurement_currency": procurement_currency,
            "procurement_unit": procurement_unit,
            "interpretation": "unit mismatch",
            "as_of": target_date.isoformat(),
            "notes": note,
            "comparable": False,
        }

    fx_used, fx_meta, fx_error = _resolve_fx_for_pair(
        market_currency,
        procurement_currency,
        target_date,
        fx_rate,
        fx_base,
        fx_quote,
        dataset.get("fx_rates"),
    )
    if fx_error:
        payload = {
            "variance_pct": None,
            "market_price": market_price,
            "procurement_price": procurement_price,
            "market_currency": market_currency,
            "market_unit": market_unit,
            "procurement_currency": procurement_currency,
            "procurement_unit": procurement_unit,
            "interpretation": fx_error,
            "as_of": target_date.isoformat(),
            "notes": note,
            "comparable": False,
        }
        if fx_error == "fx rate required":
            payload["fx_needed"] = {"base": market_currency, "quote": procurement_currency}
        return payload

    converted_market_price = converted_price
    if fx_used is not None:
        converted_market_price = converted_market_price * fx_used

    variance_pct = _pct_change(converted_market_price, procurement_price)
    interpretation = "procurement above market" if variance_pct > 0 else "procurement below market"

    return {
        "variance_pct": variance_pct,
        "market_price": market_price,
        "procurement_price": procurement_price,
        "market_currency": market_currency,
        "market_unit": market_unit,
        "procurement_currency": procurement_currency,
        "procurement_unit": procurement_unit,
        "converted_market_price": converted_market_price,
        "converted_currency": procurement_currency,
        "converted_unit": procurement_unit,
        "unit_conversion_factor": unit_factor,
        "fx_rate": fx_meta.get("rate") if fx_meta else None,
        "fx_base": fx_meta.get("base") if fx_meta else None,
        "fx_quote": fx_meta.get("quote") if fx_meta else None,
        "fx_as_of": fx_meta.get("as_of") if fx_meta else None,
        "fx_source": fx_meta.get("source") if fx_meta else None,
        "fx_note": fx_meta.get("note") if fx_meta else None,
        "interpretation": interpretation,
        "as_of": target_date.isoformat(),
        "notes": note,
        "comparable": True,
    }


def compare_procurement_vs_market_by_month(
    commodity: str,
    force_refresh: bool = False,
    fx_rate: Optional[float] = None,
    fx_base: Optional[str] = None,
    fx_quote: Optional[str] = None,
) -> Dict[str, Any]:
    logger.debug(
        "compare_procurement_vs_market_by_month commodity=%s force_refresh=%s",
        commodity,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    market = dataset["market"]
    procurement = dataset["procurement"]
    canonical = _canonicalize_commodity(commodity)

    market_df = market[market["commodity"] == canonical]
    procurement_df = procurement[procurement["commodity"] == canonical]

    if market_df.empty or procurement_df.empty:
        return {"commodity": canonical, "comparisons": [], "notes": "insufficient data"}

    market_df = market_df.copy()
    procurement_df = procurement_df.copy()
    market_df["month"] = market_df["date"].apply(lambda d: date(d.year, d.month, 1))
    procurement_df["month"] = procurement_df["date"].apply(lambda d: date(d.year, d.month, 1))

    common_months = sorted(set(market_df["month"]).intersection(set(procurement_df["month"])))
    if not common_months:
        return {"commodity": canonical, "comparisons": [], "notes": "no overlapping months"}

    comparisons: List[Dict[str, Any]] = []
    for month_start in common_months:
        market_month = market_df[market_df["month"] == month_start]
        procurement_month = procurement_df[procurement_df["month"] == month_start]
        if market_month.empty or procurement_month.empty:
            continue

        market_avg_raw = float(market_month["price"].mean())
        procurement_avg_raw = float(procurement_month["price"].mean())
        market_currency_raw, market_unit_raw = _series_metadata(market_month)
        procurement_currency_raw, procurement_unit_raw = _series_metadata(procurement_month)

        market_meta, market_err = _normalize_price_metadata(
            market_avg_raw,
            market_currency_raw,
            market_unit_raw,
        )
        procurement_meta, procurement_err = _normalize_price_metadata(
            procurement_avg_raw,
            procurement_currency_raw,
            procurement_unit_raw,
        )
        if market_err or procurement_err or market_meta is None or procurement_meta is None:
            comparisons.append(
                {
                    "month": month_start.isoformat()[:7],
                    "market_avg": market_avg_raw,
                    "procurement_avg": procurement_avg_raw,
                    "market_currency": market_currency_raw,
                    "market_unit": market_unit_raw,
                    "procurement_currency": procurement_currency_raw,
                    "procurement_unit": procurement_unit_raw,
                    "market_records": int(market_month.shape[0]),
                    "procurement_records": int(procurement_month.shape[0]),
                    "interpretation": market_err or procurement_err or "invalid price metadata",
                    "comparable": False,
                }
            )
            continue

        market_avg = market_meta["price"]
        procurement_avg = procurement_meta["price"]
        market_currency = market_meta["currency"]
        market_unit = market_meta["unit"]
        procurement_currency = procurement_meta["currency"]
        procurement_unit = procurement_meta["unit"]

        converted_price, unit_factor = _convert_price_per_unit(
            market_avg,
            market_meta["measure_unit"],
            procurement_meta["measure_unit"],
        )
        if converted_price is None:
            comparisons.append(
                {
                    "month": month_start.isoformat()[:7],
                    "market_avg": market_avg,
                    "procurement_avg": procurement_avg,
                    "market_currency": market_currency,
                    "market_unit": market_unit,
                    "procurement_currency": procurement_currency,
                    "procurement_unit": procurement_unit,
                    "market_records": int(market_month.shape[0]),
                    "procurement_records": int(procurement_month.shape[0]),
                    "interpretation": "unit mismatch",
                    "comparable": False,
                }
            )
            continue

        fx_used, fx_meta, fx_error = _resolve_fx_for_pair(
            market_currency,
            procurement_currency,
            month_start,
            fx_rate,
            fx_base,
            fx_quote,
            dataset.get("fx_rates"),
        )
        if fx_error:
            entry = {
                "month": month_start.isoformat()[:7],
                "market_avg": market_avg,
                "procurement_avg": procurement_avg,
                "market_currency": market_currency,
                "market_unit": market_unit,
                "procurement_currency": procurement_currency,
                "procurement_unit": procurement_unit,
                "market_records": int(market_month.shape[0]),
                "procurement_records": int(procurement_month.shape[0]),
                "interpretation": fx_error,
                "comparable": False,
            }
            if fx_error == "fx rate required":
                entry["fx_needed"] = {"base": market_currency, "quote": procurement_currency}
            comparisons.append(entry)
            continue

        converted_market_price = converted_price
        if fx_used is not None:
            converted_market_price = converted_market_price * fx_used

        variance_pct = _pct_change(converted_market_price, procurement_avg)
        interpretation = "procurement above market" if variance_pct > 0 else "procurement below market"

        comparisons.append(
            {
                "month": month_start.isoformat()[:7],
                "market_avg": market_avg,
                "procurement_avg": procurement_avg,
                "market_currency": market_currency,
                "market_unit": market_unit,
                "procurement_currency": procurement_currency,
                "procurement_unit": procurement_unit,
                "converted_market_avg": converted_market_price,
                "converted_currency": procurement_currency,
                "converted_unit": procurement_unit,
                "unit_conversion_factor": unit_factor,
                "fx_rate": fx_meta.get("rate") if fx_meta else None,
                "fx_base": fx_meta.get("base") if fx_meta else None,
                "fx_quote": fx_meta.get("quote") if fx_meta else None,
                "fx_as_of": fx_meta.get("as_of") if fx_meta else None,
                "fx_source": fx_meta.get("source") if fx_meta else None,
                "fx_note": fx_meta.get("note") if fx_meta else None,
                "variance_pct": variance_pct,
                "interpretation": interpretation,
                "market_records": int(market_month.shape[0]),
                "procurement_records": int(procurement_month.shape[0]),
                "comparable": True,
            }
        )

    return {
        "commodity": canonical,
        "comparisons": comparisons,
        "notes": "monthly averages",
        "method": "monthly mean of available daily prices",
        "months": len(comparisons),
    }


def variance_over_time(
    commodity: str,
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "variance_over_time commodity=%s start=%s end=%s force_refresh=%s",
        commodity,
        start_date,
        end_date,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    market = dataset["market"]
    procurement = dataset["procurement"]
    canonical = _canonicalize_commodity(commodity)
    common_dates = sorted(
        set(market[market["commodity"] == canonical]["date"]).intersection(
            set(procurement[procurement["commodity"] == canonical]["date"])
        )
    )
    start, end, note = _resolve_range(start_date, end_date, common_dates)
    if start is None or end is None:
        return {"points": [], "avg_variance_pct": None, "notes": "invalid date"}

    market = market[(market["commodity"] == canonical) & (market["date"] >= start) & (market["date"] <= end)]
    procurement = procurement[(procurement["commodity"] == canonical) & (procurement["date"] >= start) & (procurement["date"] <= end)]

    merged = pd.merge(market, procurement, on="date", suffixes=("_market", "_procurement"))
    if merged.empty:
        return {"points": [], "avg_variance_pct": None}

    merged["variance_pct"] = ((merged["price_procurement"] - merged["price_market"]) / merged["price_market"]) * 100.0
    points = [
        {"date": row["date"].isoformat(), "variance_pct": float(row["variance_pct"])}
        for _, row in merged.iterrows()
    ]
    avg_variance = float(merged["variance_pct"].mean()) if not merged.empty else None
    return {
        "points": points,
        "avg_variance_pct": avg_variance,
        "resolved_start_date": start.isoformat(),
        "resolved_end_date": end.isoformat(),
        "notes": note,
    }


def avg_procurement_cost_this_month(
    commodity: str,
    month: str,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "avg_procurement_cost_this_month commodity=%s month=%s force_refresh=%s",
        commodity,
        month,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    df = dataset["procurement"]
    canonical = _canonicalize_commodity(commodity)
    start, end = _parse_month(month)
    if start is None:
        return {"avg": None, "currency": None, "unit": None, "records": 0}
    subset = df[(df["commodity"] == canonical) & (df["date"] >= start) & (df["date"] <= end)]
    resolved_month = month
    note = "exact"
    if subset.empty:
        months = sorted(
            {
                date(item.year, item.month, 1)
                for item in df[df["commodity"] == canonical]["date"].dropna().tolist()
            }
        )
        nearest = _nearest_month(start, months)
        if nearest is None:
            return {"avg": None, "currency": None, "unit": None, "records": 0}
        resolved_month = f"{nearest.year:04d}-{nearest.month:02d}"
        start, end = _parse_month(resolved_month)
        subset = df[(df["commodity"] == canonical) & (df["date"] >= start) & (df["date"] <= end)]
        note = "nearest available"
        if subset.empty:
            return {"avg": None, "currency": None, "unit": None, "records": 0}
    avg_value = float(subset["price"].mean())
    currency, unit = _series_metadata(subset)
    return {
        "avg": avg_value,
        "currency": currency,
        "unit": unit,
        "records": int(subset.shape[0]),
        "resolved_month": resolved_month,
        "notes": note,
    }


def cross_commodity_ranking(
    month: str,
    series: str = "market",
    metric: str = "avg",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "cross_commodity_ranking month=%s series=%s metric=%s force_refresh=%s",
        month,
        series,
        metric,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    df = _select_series(dataset, series)
    start, end = _parse_month(month)
    if start is None:
        return {"most_expensive": None, "least_expensive": None, "ranking": []}
    subset = df[(df["date"] >= start) & (df["date"] <= end)]
    resolved_month = month
    note = "exact"
    if subset.empty:
        months = sorted({date(item.year, item.month, 1) for item in df["date"].dropna().tolist()})
        nearest = _nearest_month(start, months)
        if nearest is None:
            return {"most_expensive": None, "least_expensive": None, "ranking": []}
        resolved_month = f"{nearest.year:04d}-{nearest.month:02d}"
        start, end = _parse_month(resolved_month)
        subset = df[(df["date"] >= start) & (df["date"] <= end)]
        note = "nearest available"
        if subset.empty:
            return {"most_expensive": None, "least_expensive": None, "ranking": []}

    grouped = subset.groupby("commodity")["price"].mean().sort_values(ascending=False)
    ranking = []
    for commodity, avg_price in grouped.items():
        commodity_df = subset[subset["commodity"] == commodity]
        currency, unit = _series_metadata(commodity_df)
        ranking.append(
            {
                "commodity": commodity,
                "avg_price": float(avg_price),
                "currency": currency,
                "unit": unit,
            }
        )

    most_expensive = ranking[0] if ranking else None
    least_expensive = ranking[-1] if ranking else None
    return {
        "most_expensive": most_expensive,
        "least_expensive": least_expensive,
        "ranking": ranking,
        "resolved_month": resolved_month,
        "notes": note,
    }


def forecast_price(
    commodity: str,
    horizon_days: int = 30,
    series: str = "market",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "forecast_price commodity=%s horizon_days=%s series=%s force_refresh=%s",
        commodity,
        horizon_days,
        series,
        force_refresh,
    )
    dataset = _get_dataset(force_refresh=force_refresh)
    df = _select_series(dataset, series)
    canonical = _canonicalize_commodity(commodity)
    df = df[df["commodity"] == canonical].sort_values("date")
    if df.empty or len(df) < 2:
        return {
            "forecast_points": [],
            "confidence": "low",
            "method": "naive",
            "assumptions": "insufficient history",
        }

    window = df.tail(min(len(df), 60))
    prices = window["price"].tolist()
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    avg_delta = sum(deltas) / len(deltas) if deltas else 0.0

    last_date = window["date"].iloc[-1]
    last_price = float(window["price"].iloc[-1])

    points = []
    for i in range(1, horizon_days + 1):
        target_date = last_date + timedelta(days=i)
        price = max(0.0, last_price + avg_delta * i)
        points.append({"date": target_date.isoformat(), "price": float(price)})

    confidence = "medium" if len(window) >= 15 else "low"
    return {
        "forecast_points": points,
        "confidence": confidence,
        "method": "recent average daily change",
        "assumptions": "uses historical market series only",
    }


def scenario_impact(
    commodity: str,
    pct_change: float,
    baseline_volume: Optional[float] = None,
    baseline_spend: Optional[float] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    logger.debug(
        "scenario_impact commodity=%s pct_change=%s baseline_volume=%s baseline_spend=%s force_refresh=%s",
        commodity,
        pct_change,
        baseline_volume,
        baseline_spend,
        force_refresh,
    )
    pct = pct_change / 100.0
    if baseline_spend is not None:
        delta_cost = float(baseline_spend) * pct
        notes = "delta_cost uses baseline_spend"
    else:
        price_payload = get_market_price(commodity, date="latest", force_refresh=force_refresh)
        price = price_payload.get("price")
        if price is None:
            return {"delta_cost": None, "notes": "no market price available"}
        if baseline_volume is None:
            delta_cost = float(price) * pct
            notes = "delta_cost is per-unit based on current market price"
        else:
            delta_cost = float(price) * pct * float(baseline_volume)
            notes = "delta_cost uses baseline_volume"
    return {"delta_cost": float(delta_cost), "notes": notes}


def management_summary(commodity: str, force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("management_summary commodity=%s force_refresh=%s", commodity, force_refresh)
    market = get_market_price(commodity, date="latest", force_refresh=force_refresh)
    procurement = get_procurement_price(commodity, date="latest", force_refresh=force_refresh)
    trend = trend_analysis(commodity, series="market", window_days=30, force_refresh=force_refresh)
    comparison = compare_procurement_vs_market(commodity, date="latest", force_refresh=force_refresh)

    bullets = []
    if market.get("price") is not None:
        market_currency = market.get("currency")
        market_unit = market.get("unit")
        market_labels = []
        if market_currency and (not market_unit or market_currency not in str(market_unit)):
            market_labels.append(market_currency)
        if market_unit:
            market_labels.append(market_unit)
        market_suffix = f" {' '.join(market_labels)}" if market_labels else ""
        bullets.append(
            f"Market price {market['price']}{market_suffix} as of {market.get('as_of')}"
        )
    if procurement.get("price") is not None:
        procurement_currency = procurement.get("currency")
        procurement_unit = procurement.get("unit")
        procurement_labels = []
        if procurement_currency and (not procurement_unit or procurement_currency not in str(procurement_unit)):
            procurement_labels.append(procurement_currency)
        if procurement_unit:
            procurement_labels.append(procurement_unit)
        procurement_suffix = f" {' '.join(procurement_labels)}" if procurement_labels else ""
        bullets.append(
            f"Procurement price {procurement['price']}{procurement_suffix} as of {procurement.get('as_of')}"
        )
    if trend.get("pct_change") is not None:
        bullets.append(
            f"30-day market trend is {trend['direction']} ({trend['pct_change']:.2f}%)"
        )
    if comparison.get("variance_pct") is not None:
        bullets.append(
            f"Procurement variance vs market: {comparison['variance_pct']:.2f}%"
        )

    return {
        "bullets": bullets,
        "key_numbers": {
            "market_price": market.get("price"),
            "procurement_price": procurement.get("price"),
            "trend_pct_change": trend.get("pct_change"),
            "variance_pct": comparison.get("variance_pct"),
        },
    }


def get_news(commodity: str, force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("get_news commodity=%s force_refresh=%s", commodity, force_refresh)
    dataset = _get_dataset(force_refresh=force_refresh)
    news_items = dataset.get("news", [])
    canonical = _canonicalize_commodity(commodity)

    filtered = []
    for item in news_items:
        title = str(item.get("title", "")).lower()
        item_commodity = str(item.get("commodity", "")).lower()
        if canonical and (canonical in title or canonical in item_commodity):
            filtered.append(item)

    if filtered:
        return {"available": True, "items": filtered[:5], "notes": "source news"}

    movement = _data_only_movement(commodity, dataset)
    return {
        "available": False,
        "message": "No news feed is available from the data source.",
        "data_only_insights": movement,
    }


def extract_commodity_mentions(message: str, commodity_list: Optional[List[str]] = None) -> List[str]:
    logger.debug("extract_commodity_mentions message_len=%s", len(message) if message else 0)
    if not message:
        return []
    text = message.lower()
    commodity_list = commodity_list or list_commodities().get("commodities", [])
    found = set()
    for commodity in commodity_list:
        if _contains_phrase(text, commodity):
            found.add(commodity)
    for synonym, canonical in _SYNONYMS.items():
        if _contains_phrase(text, synonym):
            found.add(canonical)
    return sorted(found)


def is_commodity_allowed(commodity: str, allowed: Optional[List[str]]) -> bool:
    if not allowed:
        return False
    canonical = _canonicalize_commodity(commodity)
    return canonical in allowed


TOOL_REGISTRY = {
    "list_commodities": list_commodities,
    "resolve_commodity": resolve_commodity,
    "get_market_price": get_market_price,
    "get_procurement_price": get_procurement_price,
    "get_price_history": get_price_history,
    "trend_analysis": trend_analysis,
    "compare_procurement_vs_market": compare_procurement_vs_market,
    "compare_procurement_vs_market_by_month": compare_procurement_vs_market_by_month,
    "variance_over_time": variance_over_time,
    "avg_procurement_cost_this_month": avg_procurement_cost_this_month,
    "cross_commodity_ranking": cross_commodity_ranking,
    "forecast_price": forecast_price,
    "scenario_impact": scenario_impact,
    "management_summary": management_summary,
    "get_news": get_news,
}


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_commodities",
                "description": "List available commodities from the data source.",
                "parameters": {
                    "type": "object",
                    "properties": {"force_refresh": {"type": "boolean"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "resolve_commodity",
                "description": "Resolve a commodity name to a canonical match.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_market_price",
                "description": "Get market price for a commodity on a given date (latest by default).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "date": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_procurement_price",
                "description": "Get procurement price for a commodity on a given date (latest by default).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "date": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_price_history",
                "description": "Get historical prices for a commodity and series (market or procurement).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "series": {"type": "string", "enum": ["market", "procurement"]},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity", "series", "start_date", "end_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "trend_analysis",
                "description": "Analyze trend direction and percent change for a commodity series.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "series": {"type": "string", "enum": ["market", "procurement"]},
                        "window_days": {"type": "integer"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_procurement_vs_market",
                "description": "Compare procurement price to market price for a commodity on a date (auto FX conversion when needed).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "date": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                        "fx_rate": {"type": "number"},
                        "fx_base": {"type": "string"},
                        "fx_quote": {"type": "string"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_procurement_vs_market_by_month",
                "description": "Compare procurement vs market prices by month across all overlapping months (auto FX conversion when needed).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                        "fx_rate": {"type": "number"},
                        "fx_base": {"type": "string"},
                        "fx_quote": {"type": "string"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "variance_over_time",
                "description": "Compute procurement vs market variance over time for a commodity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity", "start_date", "end_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "avg_procurement_cost_this_month",
                "description": "Average procurement cost for a commodity in a month (YYYY-MM).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "month": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity", "month"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cross_commodity_ranking",
                "description": "Rank commodities by average price for a month.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "month": {"type": "string"},
                        "series": {"type": "string", "enum": ["market", "procurement"]},
                        "metric": {"type": "string", "enum": ["avg"]},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["month"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "forecast_price",
                "description": "Forecast commodity price over a horizon using historical series only.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "horizon_days": {"type": "integer"},
                        "series": {"type": "string", "enum": ["market", "procurement"]},
                        "force_refresh": {"type": "boolean"},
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
                        "baseline_spend": {"type": "number"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity", "pct_change"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "management_summary",
                "description": "Provide a management summary for a commodity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_news",
                "description": "Return news for a commodity if present on the data source; otherwise data-only insights.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commodity": {"type": "string"},
                        "force_refresh": {"type": "boolean"},
                    },
                    "required": ["commodity"],
                },
            },
        },
    ]


def run_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("run_tool name=%s arguments=%s", name, arguments)
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    fn = TOOL_REGISTRY[name]
    result = fn(**arguments)
    logger.info("run_tool.done name=%s", name)
    return result


def stringify_tool_result(result: Dict[str, Any]) -> str:
    logger.debug("stringify_tool_result")
    return json.dumps(result, ensure_ascii=True)


def _get_dataset(force_refresh: bool = False) -> Dict[str, Any]:
    logger.debug("dataset.load force_refresh=%s", force_refresh)
    now = time.time()
    with _CACHE_LOCK:
        if (
            not force_refresh
            and _DATA_CACHE.get("dataset") is not None
            and now - _DATA_CACHE.get("ts", 0.0) < CACHE_TTL_SECONDS
        ):
            return _DATA_CACHE["dataset"]

    dataset = _load_from_csv()
    with _CACHE_LOCK:
        _DATA_CACHE["dataset"] = dataset
        _DATA_CACHE["ts"] = now
    logger.info(
        "dataset.loaded commodities=%s market_rows=%s procurement_rows=%s",
        len(dataset.get("commodities", [])),
        len(dataset.get("market", [])),
        len(dataset.get("procurement", [])),
    )
    return dataset


def _select_series(dataset: Dict[str, Any], series: str) -> pd.DataFrame:
    if series == "procurement":
        return dataset["procurement"]
    return dataset["market"]


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    if value in ("latest", "today"):
        return None
    if value == "yesterday":
        return datetime.utcnow().date() - timedelta(days=1)
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


def _parse_month(value: str) -> Tuple[Optional[date], Optional[date]]:
    if not value or len(value) != 7:
        return None, None
    try:
        year, month = value.split("-")
        start = date(int(year), int(month), 1)
    except ValueError:
        return None, None
    if start.month == 12:
        end = date(start.year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(start.year, start.month + 1, 1) - timedelta(days=1)
    return start, end


def _resolve_range(
    start_value: str,
    end_value: str,
    available_dates: List[date],
) -> Tuple[Optional[date], Optional[date], str]:
    if not available_dates:
        return None, None, "no dates available"
    start_date, start_note = _resolve_date(start_value, available_dates)
    end_date, end_note = _resolve_date(end_value, available_dates)
    if start_date is None or end_date is None:
        return None, None, "invalid date"
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    note = f"start={start_note}; end={end_note}"
    return start_date, end_date, note


def _nearest_month(target: date, available_months: List[date]) -> Optional[date]:
    if not available_months:
        return None
    return min(available_months, key=lambda d: abs((d.year - target.year) * 12 + (d.month - target.month)))


def _get_price_from_series(df: pd.DataFrame, commodity: str, date_value: str, source: str) -> Dict[str, Any]:
    canonical = _canonicalize_commodity(commodity)
    df = df[df["commodity"] == canonical]
    if df.empty:
        return {
            "commodity": canonical,
            "price": None,
            "currency": None,
            "unit": None,
            "as_of": None,
            "source": source,
            "notes": "no data for commodity",
        }
    available_dates = sorted(df["date"].unique())
    target_date, note = _resolve_date(date_value, available_dates)
    if target_date is None:
        return {
            "commodity": canonical,
            "price": None,
            "currency": None,
            "unit": None,
            "as_of": None,
            "source": source,
            "notes": "date not available",
        }
    row = df[df["date"] == target_date]
    if row.empty:
        return {
            "commodity": canonical,
            "price": None,
            "currency": None,
            "unit": None,
            "as_of": target_date.isoformat(),
            "source": source,
            "notes": "date not available",
        }
    price = float(row.iloc[-1]["price"])
    currency, unit = _series_metadata(row)
    return {
        "commodity": canonical,
        "price": price,
        "currency": currency,
        "unit": unit,
        "as_of": target_date.isoformat(),
        "source": source,
        "notes": note,
    }


def _resolve_date(date_value: Optional[str], available_dates: List[date]) -> Tuple[Optional[date], str]:
    if not available_dates:
        return None, "no dates available"
    if date_value in (None, "", "latest", "today"):
        return max(available_dates), "latest available"
    if date_value == "yesterday":
        target = max(available_dates) - timedelta(days=1)
    else:
        parsed = _parse_date(date_value)
        if parsed is None:
            return None, "invalid date"
        target = parsed
    if target in available_dates:
        return target, "exact"
    nearest = min(available_dates, key=lambda d: abs((d - target).days))
    return nearest, "nearest available"


def _series_metadata(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    currency = None
    unit = None
    if "currency" in df.columns and not df["currency"].dropna().empty:
        currency = df["currency"].dropna().iloc[-1]
    if "unit" in df.columns and not df["unit"].dropna().empty:
        unit = df["unit"].dropna().iloc[-1]
    return currency, unit


def _measure_unit(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    text = str(unit).strip().lower()
    if "/" in text:
        text = text.split("/", 1)[1].strip()
    return text or None


def _normalize_measure_unit(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    text = str(unit).strip().lower()
    mapping = {
        "kg": "kg",
        "kgs": "kg",
        "kilogram": "kg",
        "kilograms": "kg",
        "lb": "lb",
        "lbs": "lb",
        "pound": "lb",
        "pounds": "lb",
        "tonne": "tonne",
        "tonnes": "tonne",
        "tons": "tonne",
        "ton": "tonne",
        "t": "tonne",
        "mt": "tonne",
    }
    return mapping.get(text, text)


def _convert_price_per_unit(price: float, from_unit: Optional[str], to_unit: Optional[str]) -> Tuple[Optional[float], Optional[float]]:
    if from_unit is None or to_unit is None:
        return None, None
    from_norm = _normalize_measure_unit(from_unit)
    to_norm = _normalize_measure_unit(to_unit)
    if from_norm == to_norm:
        return float(price), 1.0
    unit_to_kg = {"kg": 1.0, "tonne": 1000.0, "lb": 0.45359237}
    if from_norm in unit_to_kg and to_norm in unit_to_kg:
        factor = unit_to_kg[to_norm] / unit_to_kg[from_norm]
        return float(price) * factor, factor
    return None, None


def _normalize_price_metadata(
    price: float,
    currency: Optional[str],
    unit: Optional[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if price is None:
        return None, "missing price"
    currency_norm = currency.upper() if currency else None
    unit_text = str(unit).strip().lower() if unit else None
    unit_currency = None
    measure = None
    if unit_text:
        if "/" in unit_text:
            unit_currency, measure = unit_text.split("/", 1)
            unit_currency = unit_currency.strip()
            measure = measure.strip()
        else:
            measure = unit_text.strip()
    note = None
    if unit_currency in ("cent", "cents"):
        if not currency_norm:
            return None, "missing currency for cents unit"
        price = float(price) / 100.0
        unit_currency = currency_norm
        note = "cents to currency"
    elif unit_currency:
        unit_currency = unit_currency.upper()
        if currency_norm and unit_currency != currency_norm:
            return None, "currency mismatch in unit"
        if not currency_norm:
            currency_norm = unit_currency

    measure_norm = _normalize_measure_unit(measure)
    unit_norm = None
    if currency_norm and measure_norm:
        unit_norm = f"{currency_norm}/{measure_norm}"
    elif unit:
        unit_norm = str(unit)

    return (
        {
            "price": float(price),
            "currency": currency_norm,
            "unit": unit_norm,
            "measure_unit": measure_norm,
            "note": note,
        },
        None,
    )


def _resolve_fx_for_pair(
    procurement_currency: Optional[str],
    market_currency: Optional[str],
    target_date: date,
    fx_rate: Optional[float],
    fx_base: Optional[str],
    fx_quote: Optional[str],
    fx_df: pd.DataFrame,
) -> Tuple[Optional[float], Optional[Dict[str, Any]], Optional[str]]:
    if not procurement_currency or not market_currency or procurement_currency == market_currency:
        return None, None, None
    proc_ccy = procurement_currency.upper()
    market_ccy = market_currency.upper()
    if fx_rate is not None:
        base = (fx_base or proc_ccy).upper()
        quote = (fx_quote or market_ccy).upper()
        rate = float(fx_rate)
        if base == market_ccy and quote == proc_ccy:
            if rate == 0:
                return None, None, "invalid fx rate"
            rate = 1.0 / rate
            base = proc_ccy
            quote = market_ccy
        if base != proc_ccy or quote != market_ccy:
            return None, None, "fx rate currency mismatch"
        fx_meta = {
            "rate": rate,
            "base": base,
            "quote": quote,
            "as_of": target_date.isoformat(),
            "source": "user",
            "note": "user provided",
        }
        return rate, fx_meta, None

    fx_meta = _get_fx_rate(proc_ccy, market_ccy, target_date, fx_df)
    if not fx_meta:
        return None, None, "fx rate required"
    return float(fx_meta["rate"]), fx_meta, None


def _fetch_fx_rate_live(base: str, quote: str, target_date: date) -> Optional[Dict[str, Any]]:
    if not FX_ALLOW_LIVE:
        return None
    cache_key = (base.upper(), quote.upper(), target_date.isoformat())
    cached = _FX_LIVE_CACHE.get(cache_key)
    if cached:
        return dict(cached)
    latest_key = (base.upper(), quote.upper(), "latest")
    latest_cached = _FX_LIVE_CACHE.get(latest_key)
    if latest_cached:
        return dict(latest_cached)
    if FX_API_PROVIDER == "frankfurter":
        if (base.upper(), quote.upper()) in _FX_UNSUPPORTED_PAIRS:
            result = None
        else:
            result = _fetch_fx_rate_frankfurter(base, quote, target_date)
        if result:
            _FX_LIVE_CACHE[cache_key] = dict(result)
            return result
        if FX_FALLBACK_PROVIDER:
            fallback = _fetch_fx_rate_fxratesapi_latest(base, quote)
            if fallback:
                _FX_LIVE_CACHE[cache_key] = dict(fallback)
                if fallback.get("note") == "latest rate used":
                    _FX_LIVE_CACHE[latest_key] = dict(fallback)
                return fallback
        return None
    logger.warning("fx.live.unsupported provider=%s", FX_API_PROVIDER)
    return None


def _fetch_fx_rate_frankfurter(base: str, quote: str, target_date: date) -> Optional[Dict[str, Any]]:
    base_ccy = base.upper()
    quote_ccy = quote.upper()
    url = f"{FX_API_URL}/{target_date.isoformat()}"
    params = {"base": base_ccy, "symbols": quote_ccy}
    try:
        response = requests.get(url, params=params, timeout=FX_API_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        if status == 404:
            _FX_UNSUPPORTED_PAIRS.add((base_ccy, quote_ccy))
            logger.info("fx.live.unsupported provider=frankfurter base=%s quote=%s", base_ccy, quote_ccy)
            return None
        logger.exception("fx.live.error provider=frankfurter base=%s quote=%s", base_ccy, quote_ccy)
        return None
    except requests.RequestException:
        logger.exception("fx.live.error provider=frankfurter base=%s quote=%s", base_ccy, quote_ccy)
        return None
    rates = payload.get("rates") or {}
    if quote_ccy not in rates:
        logger.warning("fx.live.missing_rate provider=frankfurter base=%s quote=%s", base_ccy, quote_ccy)
        return None
    rate = float(rates[quote_ccy])
    as_of = payload.get("date") or target_date.isoformat()
    return {
        "rate": rate,
        "base": base_ccy,
        "quote": quote_ccy,
        "as_of": as_of,
        "source": "frankfurter",
        "note": "live api",
    }


def _fetch_fx_rate_fxratesapi_latest(base: str, quote: str) -> Optional[Dict[str, Any]]:
    base_ccy = base.upper()
    quote_ccy = quote.upper()
    url = f"{FX_FALLBACK_URL}/latest"
    params = {"base": base_ccy, "symbols": quote_ccy}
    try:
        response = requests.get(url, params=params, timeout=FX_API_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        logger.exception("fx.live.error provider=fxratesapi base=%s quote=%s", base_ccy, quote_ccy)
        return None
    if not payload.get("success", True):
        logger.warning("fx.live.failure provider=fxratesapi base=%s quote=%s", base_ccy, quote_ccy)
        return None
    rates = payload.get("rates") or {}
    if quote_ccy not in rates:
        # Try inverse
        params = {"base": quote_ccy, "symbols": base_ccy}
        try:
            response = requests.get(url, params=params, timeout=FX_API_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            logger.exception("fx.live.error provider=fxratesapi base=%s quote=%s", quote_ccy, base_ccy)
            return None
        rates = payload.get("rates") or {}
        if base_ccy not in rates:
            logger.warning("fx.live.missing_rate provider=fxratesapi base=%s quote=%s", base_ccy, quote_ccy)
            return None
        rate = float(rates[base_ccy])
        if rate == 0:
            return None
        rate = 1.0 / rate
    else:
        rate = float(rates[quote_ccy])
    as_of = payload.get("date") or payload.get("timestamp")
    return {
        "rate": rate,
        "base": base_ccy,
        "quote": quote_ccy,
        "as_of": as_of,
        "source": "fxratesapi",
        "note": "latest rate used",
    }


def _get_fx_rate(
    base: str,
    quote: str,
    target_date: date,
    fx_df: pd.DataFrame,
) -> Optional[Dict[str, Any]]:
    if not base or not quote:
        return None
    base_ccy = base.upper()
    quote_ccy = quote.upper()
    if base_ccy == quote_ccy:
        return {
            "rate": 1.0,
            "base": base_ccy,
            "quote": quote_ccy,
            "as_of": target_date.isoformat(),
            "source": "identity",
            "note": "same currency",
        }
    if fx_df is not None and not fx_df.empty:
        direct = fx_df[(fx_df["base"] == base_ccy) & (fx_df["quote"] == quote_ccy)]
        inverted = False
        pool = direct
        if pool.empty:
            pool = fx_df[(fx_df["base"] == quote_ccy) & (fx_df["quote"] == base_ccy)]
            inverted = not pool.empty
        if not pool.empty:
            available_dates = sorted(pool["date"].unique())
            resolved_date, note = _resolve_date(target_date.isoformat(), available_dates)
            if resolved_date is None:
                return None
            row = pool[pool["date"] == resolved_date]
            if row.empty:
                return None
            rate = float(row.iloc[-1]["rate"])
            source = row.iloc[-1].get("source") if "source" in row.columns else None
            if inverted:
                if rate == 0:
                    return None
                rate = 1.0 / rate
            return {
                "rate": float(rate),
                "base": base_ccy,
                "quote": quote_ccy,
                "as_of": resolved_date.isoformat(),
                "source": source,
                "note": "inverse used" if inverted else note,
            }

    return _fetch_fx_rate_live(base_ccy, quote_ccy, target_date)


def _canonicalize_commodity(value: Optional[str]) -> str:
    if not value:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return _SYNONYMS.get(text, text)


def _pct_change(start: float, end: float) -> Optional[float]:
    if start == 0:
        return None
    return round(((end - start) / start) * 100.0, 4)


def _direction_from_pct(pct: Optional[float]) -> Optional[str]:
    if pct is None:
        return None
    if pct > 0.2:
        return "up"
    if pct < -0.2:
        return "down"
    return "flat"


def _data_only_movement(commodity: str, dataset: Dict[str, Any]) -> Dict[str, Any]:
    df = dataset["market"]
    canonical = _canonicalize_commodity(commodity)
    subset = df[df["commodity"] == canonical].sort_values("date")
    if subset.empty or len(subset) < 2:
        return {"notes": "insufficient market history"}

    recent = subset.tail(30)
    start_price = float(recent.iloc[0]["price"])
    end_price = float(recent.iloc[-1]["price"])
    pct_change = _pct_change(start_price, end_price)

    daily_pct = recent["price"].pct_change().dropna() * 100.0
    volatility = float(daily_pct.std()) if not daily_pct.empty else None

    return {
        "window_days": len(recent),
        "start_price": start_price,
        "end_price": end_price,
        "pct_change": pct_change,
        "volatility_pct": volatility,
    }


def _contains_phrase(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def _load_from_csv() -> Dict[str, Any]:
    logger.info("load_from_csv data_dir=%s", DATA_DIR)
    market_df = _load_csv(MARKET_CSV)
    procurement_df = _load_csv(PROCUREMENT_CSV)
    procurement_df = _apply_procurement_overrides(procurement_df, market_df)
    fx_df = _load_fx_rates()
    meta = _load_meta()
    news_items = _load_news()

    meta.setdefault("source", "price-teal-gamma")
    meta["date_range"] = {
        "market": _date_range_from_df(market_df),
        "procurement": _date_range_from_df(procurement_df),
    }

    commodities = sorted(set(market_df["commodity"].unique()).union(procurement_df["commodity"].unique()))

    return {
        "market": market_df,
        "procurement": procurement_df,
        "fx_rates": fx_df,
        "commodities": commodities,
        "meta": meta,
        "news": news_items,
    }


def _load_csv(path: str) -> pd.DataFrame:
    logger.debug("load_csv path=%s", path)
    if not os.path.exists(path):
        logger.warning("load_csv.missing path=%s", path)
        return pd.DataFrame(columns=["commodity", "date", "price", "currency", "unit"])
    df = pd.read_csv(path)
    if df.empty:
        logger.warning("load_csv.empty path=%s", path)
        return pd.DataFrame(columns=["commodity", "date", "price", "currency", "unit"])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.date
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["commodity"] = df["commodity"].apply(_canonicalize_commodity)
    for col in ("currency", "unit"):
        if col not in df.columns:
            df[col] = None
    df = df.dropna(subset=["commodity", "date", "price"])
    result = df[["commodity", "date", "price", "currency", "unit"]].sort_values(
        ["commodity", "date"]
    )
    logger.debug("load_csv.done path=%s rows=%s", path, len(result))
    return result


def _apply_procurement_overrides(procurement_df: pd.DataFrame, market_df: pd.DataFrame) -> pd.DataFrame:
    if not _PROCUREMENT_FIXED_PRICES:
        return procurement_df
    result = procurement_df.copy()
    for commodity, spec in _PROCUREMENT_FIXED_PRICES.items():
        canonical = _canonicalize_commodity(commodity)
        market_dates = (
            market_df[market_df["commodity"] == canonical]["date"].dropna().unique().tolist()
        )
        procurement_dates = (
            result[result["commodity"] == canonical]["date"].dropna().unique().tolist()
        )
        dates = market_dates or procurement_dates
        if not dates:
            dates = [datetime.utcnow().date()]
        result = result[result["commodity"] != canonical]
        override_df = pd.DataFrame(
            {
                "commodity": [canonical] * len(dates),
                "date": dates,
                "price": [spec["price"]] * len(dates),
                "currency": [spec.get("currency")] * len(dates),
                "unit": [spec.get("unit")] * len(dates),
            }
        )
        result = pd.concat([result, override_df], ignore_index=True)
    return result.sort_values(["commodity", "date"])


def _load_meta() -> Dict[str, Any]:
    if not os.path.exists(META_JSON):
        logger.warning("load_meta.missing path=%s", META_JSON)
        return {"source": "price-teal-gamma", "captured_at": None, "endpoints": []}
    try:
        with open(META_JSON, "r", encoding="utf-8") as handle:
            logger.debug("load_meta.ok path=%s", META_JSON)
            return json.load(handle)
    except json.JSONDecodeError:
        logger.warning("load_meta.invalid path=%s", META_JSON)
        return {"source": "price-teal-gamma", "captured_at": None, "endpoints": []}


def _load_news() -> List[Dict[str, Any]]:
    if not os.path.exists(NEWS_JSON):
        logger.warning("load_news.missing path=%s", NEWS_JSON)
        return []
    try:
        with open(NEWS_JSON, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        logger.warning("load_news.invalid path=%s", NEWS_JSON)
        return []


def _load_fx_rates() -> pd.DataFrame:
    if not os.path.exists(FX_CSV):
        logger.info("load_fx_rates.missing path=%s", FX_CSV)
        return pd.DataFrame(columns=["base", "quote", "date", "rate", "source"])
    df = pd.read_csv(FX_CSV)
    if df.empty:
        logger.info("load_fx_rates.empty path=%s", FX_CSV)
        return pd.DataFrame(columns=["base", "quote", "date", "rate", "source"])
    for col in ("base", "quote", "date", "rate"):
        if col not in df.columns:
            df[col] = None
    if "source" not in df.columns:
        df["source"] = None
    df["base"] = df["base"].astype(str).str.upper().str.strip()
    df["quote"] = df["quote"].astype(str).str.upper().str.strip()
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.date
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df = df.dropna(subset=["base", "quote", "date", "rate"])
    return df[["base", "quote", "date", "rate", "source"]].sort_values(["base", "quote", "date"])


def build_source_report(dataset: Dict[str, Any]) -> str:
    meta = dataset.get("meta", {})
    commodities = dataset.get("commodities", [])
    date_range = meta.get("date_range", {})
    return (
        "data_source_report "
        f"commodities={commodities} "
        f"market_range={date_range.get('market')} "
        f"procurement_range={date_range.get('procurement')} "
        f"data_dir={DATA_DIR}"
    )


def _date_range_from_df(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    if df.empty:
        return (None, None)
    return (
        df["date"].min().isoformat(),
        df["date"].max().isoformat(),
    )


def _empty_dataset() -> Dict[str, Any]:
    return {
        "market": pd.DataFrame(columns=["commodity", "date", "price", "currency", "unit"]),
        "procurement": pd.DataFrame(columns=["commodity", "date", "price", "currency", "unit"]),
        "fx_rates": pd.DataFrame(columns=["base", "quote", "date", "rate", "source"]),
        "commodities": [],
        "meta": {"source": "price-teal-gamma", "captured_at": None, "date_range": {}},
        "news": [],
    }

