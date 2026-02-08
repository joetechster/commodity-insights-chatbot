import asyncio
import json
import logging
import os
import re
import threading
import requests
from io import StringIO
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from bs4 import BeautifulSoup

from env import load_env

load_env()

SOURCE_URL = "https://price-teal-gamma.vercel.app/"
MAX_JSON_BYTES = int(os.getenv("CRAWLER_MAX_JSON_BYTES", "1048576"))
DEFAULT_TIMEOUT_MS = int(os.getenv("CRAWLER_TIMEOUT_MS", "20000"))

logger = logging.getLogger("commodity_bot.crawler")

_DATE_KEYS = ("date", "day", "time", "timestamp", "x", "t")
_VALUE_KEYS = ("price", "value", "avg", "close", "last", "y", "v")
_COMMODITY_KEYS = ("commodity", "name", "product", "item", "material")
_CURRENCY_KEYS = ("currency", "ccy")
_UNIT_KEYS = ("unit", "uom")

_SERIES_MARKET_HINTS = ("market", "world", "spot", "price", "benchmark")
_SERIES_PROCUREMENT_HINTS = ("procure", "tolaram", "purchase", "buy", "enterprise")

_TABLE_IGNORE_KEYS = {
    "data",
    "series",
    "prices",
    "market",
    "procurement",
    "history",
    "records",
    "items",
}


async def crawl_site(source_url: str = SOURCE_URL) -> Dict[str, Any]:
    """Crawl the source app with Playwright and capture JSON responses + DOM."""
    from playwright.async_api import async_playwright

    logger.info("crawl_site.start url=%s", source_url)
    captured: Dict[str, Any] = {
        "source_url": source_url,
        "captured_at": datetime.utcnow().isoformat() + "Z",
        "responses": [],
        "dom_html": None,
    }

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(response):
            try:
                if response.status >= 400:
                    return
                body = await response.body()
                if not body or len(body) > MAX_JSON_BYTES:
                    return
                text = body.decode("utf-8", errors="ignore")
                content_type = response.headers.get("content-type", "")
                url = response.url

                if "csv" in content_type or url.endswith(".csv"):
                    logger.debug("crawl_site.capture_csv url=%s", url)
                    captured["responses"].append(
                        {
                            "url": url,
                            "status": response.status,
                            "headers": dict(response.headers),
                            "body": text,
                            "kind": "csv",
                        }
                    )
                    return

                looks_like_json = text.lstrip().startswith(("{", "["))
                if "json" not in content_type and not url.endswith(".json") and not looks_like_json:
                    return
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    return
                logger.debug("crawl_site.capture_json url=%s", url)
                captured["responses"].append(
                    {
                        "url": url,
                        "status": response.status,
                        "headers": dict(response.headers),
                        "body": payload,
                        "kind": "json",
                    }
                )
            except Exception:
                logger.debug("response capture failed", exc_info=True)

        page.on("response", handle_response)
        await page.goto(source_url, wait_until="networkidle", timeout=DEFAULT_TIMEOUT_MS)
        await page.wait_for_timeout(1500)
        captured["dom_html"] = await page.content()
        await browser.close()

    logger.info("crawl_site.done responses=%s dom_len=%s", len(captured["responses"]), len(captured["dom_html"] or ""))
    return captured


def parse_captured_json(raw_capture: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("parse_captured_json.start")
    market_records: List[Dict[str, Any]] = []
    procurement_records: List[Dict[str, Any]] = []
    news_items: List[Dict[str, Any]] = []
    used_endpoints: List[str] = []

    for response in raw_capture.get("responses", []) or []:
        payload = response.get("body")
        if payload is None:
            continue
        url = response.get("url", "")
        kind = response.get("kind", "json")
        if kind == "csv":
            extracted = _extract_from_csv(payload, url)
        else:
            extracted = _extract_from_payload(payload, url)
        if extracted["market_records"] or extracted["procurement_records"]:
            used_endpoints.append(url)
        market_records.extend(extracted["market_records"])
        procurement_records.extend(extracted["procurement_records"])
        news_items.extend(extracted["news_items"])

    if not market_records or not procurement_records:
        dom_dataset = parse_dom_fallback(raw_capture.get("dom_html"), raw_capture.get("captured_at"))
        market_records.extend(dom_dataset.get("market_records", []))
        procurement_records.extend(dom_dataset.get("procurement_records", []))
        news_items.extend(dom_dataset.get("news_items", []))
        used_endpoints.extend(dom_dataset.get("used_sources", []))

    return {
        "market_records": market_records,
        "procurement_records": procurement_records,
        "news": news_items,
        "meta": {
            "source_url": raw_capture.get("source_url", SOURCE_URL),
            "captured_at": raw_capture.get("captured_at"),
            "endpoints": used_endpoints,
        },
    }


def parse_dom_fallback(page_or_html: Any, as_of: Optional[str] = None) -> Dict[str, Any]:
    logger.info("parse_dom_fallback.start")
    if not page_or_html:
        return {"market_records": [], "procurement_records": [], "news_items": [], "used_sources": []}

    if hasattr(page_or_html, "content"):
        html = page_or_html.content()
    else:
        html = page_or_html

    market_records: List[Dict[str, Any]] = []
    procurement_records: List[Dict[str, Any]] = []
    news_items: List[Dict[str, Any]] = []
    used_sources: List[str] = []

    soup = BeautifulSoup(html, "html.parser")
    next_data = soup.find("script", id="__NEXT_DATA__")
    if next_data and next_data.string:
        try:
            payload = json.loads(next_data.string)
            extracted = _extract_from_payload(payload, "dom:__NEXT_DATA__")
            market_records.extend(extracted["market_records"])
            procurement_records.extend(extracted["procurement_records"])
            news_items.extend(extracted["news_items"])
            used_sources.append("dom:__NEXT_DATA__")
        except json.JSONDecodeError:
            pass

    try:
        tables = pd.read_html(html)
    except Exception:
        tables = []

    for table in tables:
        if table.empty:
            continue
        cols = [str(c).strip().lower() for c in table.columns]
        if not any("price" in c or "value" in c for c in cols):
            continue
        if not any("date" in c or "day" in c for c in cols):
            continue
        context = " ".join(cols)
        series_type = _infer_series_type(context)
        for _, row in table.iterrows():
            record = {col: row[idx] for idx, col in enumerate(cols)}
            commodity = record.get("commodity") or record.get("name") or record.get("product")
            date_value = _first_present(record, _DATE_KEYS)
            price_value = _first_present(record, _VALUE_KEYS)
            if commodity is None or date_value is None or price_value is None:
                continue
            point = {
                "commodity": commodity,
                "date": date_value,
                "price": price_value,
                "currency": record.get("currency"),
                "unit": record.get("unit"),
            }
            if series_type == "procurement":
                procurement_records.append(point)
            else:
                market_records.append(point)

    if market_records or procurement_records:
        used_sources.append("dom:tables")

    comparison = _extract_price_comparison(soup, as_of)
    market_records.extend(comparison["market_records"])
    procurement_records.extend(comparison["procurement_records"])

    if comparison["market_records"] or comparison["procurement_records"]:
        used_sources.append("dom:price_comparison")

    bundle_procurement = _extract_procurement_from_bundle(soup, as_of)
    procurement_records.extend(bundle_procurement["procurement_records"])
    if bundle_procurement["procurement_records"]:
        used_sources.append("bundle:procurement_records")

    return {
        "market_records": market_records,
        "procurement_records": procurement_records,
        "news_items": news_items,
        "used_sources": used_sources,
    }


def normalize_dataset(dataset: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("normalize_dataset.start")
    market_df = _normalize_records(dataset.get("market_records", []))
    procurement_df = _normalize_records(dataset.get("procurement_records", []))

    commodities = sorted(set(market_df["commodity"].unique()).union(procurement_df["commodity"].unique()))

    meta = dataset.get("meta", {})
    meta["source"] = "price-teal-gamma"

    date_range = {
        "market": _date_range_from_df(market_df),
        "procurement": _date_range_from_df(procurement_df),
    }
    meta["date_range"] = date_range

    return {
        "market": market_df,
        "procurement": procurement_df,
        "commodities": commodities,
        "meta": meta,
        "news": dataset.get("news", []),
    }


def load_dataset(
    fixture_path: Optional[str] = None,
    allow_live: bool = True,
) -> Dict[str, Any]:
    logger.info("load_dataset.start fixture_path=%s allow_live=%s", fixture_path, allow_live)
    fixture_path = fixture_path or os.getenv("CRAWLER_FIXTURE")
    allow_live_env = os.getenv("CRAWLER_ALLOW_LIVE")
    if allow_live_env is not None:
        allow_live = allow_live_env.lower() not in ("0", "false", "no")

    raw_capture: Optional[Dict[str, Any]] = None

    if fixture_path:
        raw_capture = _load_fixture(fixture_path)

    if raw_capture is None and allow_live:
        try:
            raw_capture = _run_async(crawl_site)
        except Exception:
            logger.exception("live crawl failed")

    if raw_capture is None and fixture_path:
        raw_capture = _load_fixture(fixture_path)

    if raw_capture is None:
        raw_capture = {
            "source_url": SOURCE_URL,
            "captured_at": datetime.utcnow().isoformat() + "Z",
            "responses": [],
            "dom_html": None,
        }

    parsed = parse_captured_json(raw_capture)
    dataset = normalize_dataset(parsed)
    logger.info(
        "load_dataset.done market_records=%s procurement_records=%s",
        len(dataset.get("market", [])),
        len(dataset.get("procurement", [])),
    )
    return dataset


def build_source_report(dataset: Dict[str, Any]) -> str:
    meta = dataset.get("meta", {})
    commodities = dataset.get("commodities", [])
    date_range = meta.get("date_range", {})
    endpoints = meta.get("endpoints", [])
    return (
        "data_source_report "
        f"commodities={commodities} "
        f"market_range={date_range.get('market')} "
        f"procurement_range={date_range.get('procurement')} "
        f"endpoints={endpoints}"
    )


def _load_fixture(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        logger.warning("fixture not found: %s", path)
    except json.JSONDecodeError:
        logger.warning("fixture invalid json: %s", path)
    return None


def _normalize_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["commodity", "date", "price", "currency", "unit"])

    df = pd.DataFrame(records)
    df = df.rename(columns={"value": "price"})
    if "price" not in df.columns:
        df["price"] = None
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.date
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["commodity"] = df["commodity"].apply(_canonicalize_commodity)
    for col in ("currency", "unit"):
        if col not in df.columns:
            df[col] = None
    df = df.dropna(subset=["commodity", "date", "price"])
    df = df.drop_duplicates(subset=["commodity", "date", "price", "currency", "unit"])
    return df[["commodity", "date", "price", "currency", "unit"]].sort_values(
        ["commodity", "date"]
    )


def _date_range_from_df(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    if df.empty:
        return (None, None)
    return (
        df["date"].min().isoformat(),
        df["date"].max().isoformat(),
    )


def _canonicalize_commodity(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    synonyms = {"soya": "soybeans", "soy": "soybeans", "maize": "corn"}
    return synonyms.get(text, text)


def _extract_from_payload(payload: Any, url: str) -> Dict[str, Any]:
    market_records: List[Dict[str, Any]] = []
    procurement_records: List[Dict[str, Any]] = []
    news_items: List[Dict[str, Any]] = []

    def walk(obj: Any, context: Dict[str, Any]):
        if isinstance(obj, dict):
            local = dict(context)
            commodity = _first_present(obj, _COMMODITY_KEYS)
            currency = _first_present(obj, _CURRENCY_KEYS)
            unit = _first_present(obj, _UNIT_KEYS)
            if commodity:
                local["commodity"] = commodity
            if currency:
                local["currency"] = currency
            if unit:
                local["unit"] = unit

            for key, value in obj.items():
                key_text = str(key).lower()
                if isinstance(value, list) and _looks_like_timeseries(value):
                    series_type = _infer_series_type(f"{url} {key_text} {local.get('series_hint', '')}")
                    records = _records_from_list(value, local, series_type, key_text)
                    _assign_records(records, series_type)
                else:
                    walk(value, {**local, "series_hint": key_text})
        elif isinstance(obj, list):
            if _looks_like_timeseries(obj):
                series_type = _infer_series_type(f"{url} {context.get('series_hint', '')}")
                records = _records_from_list(obj, context, series_type, context.get("series_hint"))
                _assign_records(records, series_type)
            else:
                for item in obj:
                    walk(item, context)

    def _assign_records(records: List[Dict[str, Any]], series_type: str):
        if not records:
            return
        if series_type == "procurement":
            procurement_records.extend(records)
        elif series_type == "market":
            market_records.extend(records)
        else:
            # unknown: prefer market if market empty
            if not market_records:
                market_records.extend(records)
            else:
                procurement_records.extend(records)

    walk(payload, {"series_hint": ""})

    # optional news detection
    if isinstance(payload, dict):
        news = payload.get("news") or payload.get("articles") or payload.get("items")
        if isinstance(news, list):
            for item in news:
                if isinstance(item, dict) and item.get("title"):
                    news_items.append(item)

    return {
        "market_records": market_records,
        "procurement_records": procurement_records,
        "news_items": news_items,
    }


def _extract_from_csv(text: str, url: str) -> Dict[str, Any]:
    logger.debug("extract_from_csv url=%s", url)
    commodity = _infer_commodity_from_url(url)
    if not commodity:
        return {"market_records": [], "procurement_records": [], "news_items": []}

    try:
        df = pd.read_csv(StringIO(text), header=None)
    except Exception:
        return {"market_records": [], "procurement_records": [], "news_items": []}

    if df.empty:
        return {"market_records": [], "procurement_records": [], "news_items": []}

    # If header row present, read with headers and try to map.
    if df.iloc[0].astype(str).str.contains("date", case=False, regex=False).any():
        try:
            df = pd.read_csv(StringIO(text))
            date_col = next((c for c in df.columns if "date" in str(c).lower()), None)
            price_col = next(
                (c for c in df.columns if str(c).lower() in ("close", "price", "value")), None
            )
            if date_col is None or price_col is None:
                return {"market_records": [], "procurement_records": [], "news_items": []}
            records = []
            for _, row in df.iterrows():
                records.append(
                    {
                        "commodity": commodity,
                        "date": row[date_col],
                        "price": row[price_col],
                        "currency": _currency_from_commodity(commodity),
                        "unit": _unit_from_commodity(commodity),
                    }
                )
            return {"market_records": records, "procurement_records": [], "news_items": []}
        except Exception:
            return {"market_records": [], "procurement_records": [], "news_items": []}

    # Assume format: symbol, date, open, high, low, close, volume, open_interest
    if df.shape[1] < 6:
        return {"market_records": [], "procurement_records": [], "news_items": []}

    records = []
    for _, row in df.iterrows():
        records.append(
            {
                "commodity": commodity,
                "date": row[1],
                "price": row[5],
                "currency": _currency_from_commodity(commodity),
                "unit": _unit_from_commodity(commodity),
            }
        )

    return {"market_records": records, "procurement_records": [], "news_items": []}


def _extract_price_comparison(soup: BeautifulSoup, as_of: Optional[str]) -> Dict[str, Any]:
    logger.debug("extract_price_comparison.start")
    market_records: List[Dict[str, Any]] = []
    procurement_records: List[Dict[str, Any]] = []
    as_of_date = None
    if as_of:
        try:
            as_of_date = pd.to_datetime(as_of, utc=True, errors="coerce").date().isoformat()
        except Exception:
            as_of_date = None
    if not as_of_date:
        as_of_date = datetime.utcnow().date().isoformat()

    headers = soup.find_all(string=lambda t: t and "Price Comparison" in t)
    for header in headers:
        commodity_text = header.split(" - Price Comparison")[0].strip()
        commodity = _canonicalize_commodity(commodity_text)
        section = header.parent
        for _ in range(6):
            if section and "Your Price" in section.get_text():
                break
            section = section.parent
        if not section:
            continue
        parts = [part.strip() for part in section.get_text(" | ", strip=True).split("|")]
        your_price = _parse_price_token(parts, "Your Price")
        market_price = _parse_price_token(parts, "Market Price")

        if your_price:
            procurement_records.append(
                {
                    "commodity": commodity,
                    "date": as_of_date,
                    "price": your_price["price"],
                    "currency": your_price.get("currency"),
                    "unit": your_price.get("unit"),
                }
            )
        if market_price:
            market_records.append(
                {
                    "commodity": commodity,
                    "date": as_of_date,
                    "price": market_price["price"],
                    "currency": market_price.get("currency"),
                    "unit": market_price.get("unit"),
                }
            )

    return {"market_records": market_records, "procurement_records": procurement_records}


def _parse_price_token(parts: List[str], label: str) -> Optional[Dict[str, Any]]:
    if label not in parts:
        return None
    idx = parts.index(label)
    if idx + 1 >= len(parts):
        return None
    token = parts[idx + 1]
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Z]{2,3})/([A-Za-z0-9]+)", token)
    if not match:
        return None
    return {
        "price": float(match.group(1)),
        "currency": match.group(2),
        "unit": f"{match.group(2)}/{match.group(3)}",
    }


def _extract_procurement_from_bundle(soup: BeautifulSoup, as_of: Optional[str]) -> Dict[str, Any]:
    logger.debug("extract_procurement_from_bundle.start")
    script_src = None
    for script in soup.find_all("script"):
        src = script.get("src")
        if src and "static/js" in src and "main" in src:
            script_src = src
            break
    if not script_src:
        return {"procurement_records": []}

    bundle_url = script_src
    if bundle_url.startswith("/"):
        bundle_url = SOURCE_URL.rstrip("/") + bundle_url

    try:
        js_text = requests.get(bundle_url, timeout=20).text
    except requests.RequestException:
        return {"procurement_records": []}

    jp = _extract_js_array(js_text, "jP")
    replacements = {"jP": json.dumps(jp)} if jp else None
    zp = _extract_js_object(js_text, "ZP", replacements=replacements)

    if not jp and not zp:
        return {"procurement_records": []}

    as_of_date = _resolve_as_of_date(as_of)
    procurement_records: List[Dict[str, Any]] = []

    if jp:
        for key in ("wheat", "milling_wheat"):
            procurement_records.extend(
                _records_from_procurement_list(jp, key, as_of_date)
            )

    if isinstance(zp, dict):
        for key, values in zp.items():
            if key in ("wheat", "milling_wheat") and jp:
                values = jp
            if not isinstance(values, list):
                continue
            procurement_records.extend(
                _records_from_procurement_list(values, key, as_of_date)
            )

    return {"procurement_records": procurement_records}


def _records_from_procurement_list(values: List[Dict[str, Any]], key: str, as_of_date: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    commodity = _canonicalize_commodity(_normalize_procurement_key(key))
    for item in values:
        if not isinstance(item, dict):
            continue
        date_value = item.get("poDate") or item.get("date") or as_of_date
        price_value = item.get("rate") or item.get("costPerUnit") or item.get("price")
        if date_value is None or price_value is None:
            continue
        records.append(
            {
                "commodity": commodity,
                "date": date_value,
                "price": price_value,
                "currency": item.get("currency") or _currency_from_commodity(commodity),
                "unit": _unit_from_procurement(item, commodity),
            }
        )
    return records


def _normalize_procurement_key(key: str) -> str:
    mapping = {
        "palm": "palm oil",
        "crude_palm": "palm oil",
        "brent": "brent crude oil",
        "alum": "aluminum",
        "alumnium": "aluminum",
    }
    return mapping.get(key, key)


def _unit_from_procurement(item: Dict[str, Any], commodity: str) -> Optional[str]:
    uom = item.get("uom")
    currency = item.get("currency") or _currency_from_commodity(commodity)
    if uom and currency:
        return f"{currency}/{str(uom).lower()}"
    default_unit = _unit_from_commodity(commodity)
    if default_unit and currency and "/" in default_unit:
        return f"{currency}/{default_unit.split('/', 1)[1]}"
    return default_unit


def _resolve_as_of_date(as_of: Optional[str]) -> str:
    if as_of:
        try:
            parsed = pd.to_datetime(as_of, utc=True, errors="coerce")
            if not pd.isna(parsed):
                return parsed.date().isoformat()
        except Exception:
            pass
    return datetime.utcnow().date().isoformat()


def _extract_js_array(js_text: str, var_name: str) -> List[Dict[str, Any]]:
    logger.debug("extract_js_array var=%s", var_name)
    token = f"{var_name}="
    idx = js_text.find(token)
    if idx == -1:
        return []
    start = js_text.find("[", idx)
    if start == -1:
        return []
    array_str = _slice_brackets(js_text, start, "[", "]")
    if not array_str:
        return []
    json_str = _js_to_json(array_str)
    try:
        data = json.loads(json_str)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _extract_js_object(js_text: str, var_name: str, replacements: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    logger.debug("extract_js_object var=%s", var_name)
    token = f"{var_name}="
    idx = js_text.find(token)
    if idx == -1:
        return {}
    start = js_text.find("{", idx)
    if start == -1:
        return {}
    obj_str = _slice_brackets(js_text, start, "{", "}")
    if not obj_str:
        return {}
    if replacements:
        for key, value in replacements.items():
            pattern = rf"(:\s*){re.escape(key)}(\s*[}},])"
            obj_str = re.sub(pattern, lambda m: f"{m.group(1)}{value}{m.group(2)}", obj_str)
    json_str = _js_to_json(obj_str)
    try:
        data = json.loads(json_str)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _slice_brackets(text: str, start: int, open_char: str, close_char: str) -> Optional[str]:
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == "\"":
                in_string = False
        else:
            if char == "\"":
                in_string = True
            elif char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return text[start:idx + 1]
    return None


def _js_to_json(value: str) -> str:
    converted = re.sub(r"([,{])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', value)
    converted = re.sub(r"\bundefined\b", "null", converted)
    converted = re.sub(r"\bNaN\b", "null", converted)
    converted = re.sub(r"(?<=[:\[,])\s*-\.(\d+)", r"-0.\1", converted)
    converted = re.sub(r"(?<=[:\[,])\s*\.(\d+)", r"0.\1", converted)
    converted = re.sub(r",\s*([}\]])", r"\1", converted)
    return converted


def _infer_commodity_from_url(url: str) -> Optional[str]:
    base = os.path.basename(url.split("?")[0])
    name = base.split(".")[0].lower()
    mapping = {
        "wheat": "wheat",
        "millingwheat": "milling wheat",
        "sugar": "sugar",
        "palmoil": "palm oil",
        "brentcrude": "brent crude oil",
        "alumnium": "aluminum",
    }
    return mapping.get(name, name if name else None)


def _currency_from_commodity(commodity: str) -> Optional[str]:
    mapping = {
        "wheat": "USD",
        "milling wheat": "EUR",
        "sugar": "USD",
        "palm oil": "MYR",
        "brent crude oil": "USD",
        "aluminum": "USD",
    }
    return mapping.get(commodity)


def _unit_from_commodity(commodity: str) -> Optional[str]:
    mapping = {
        "wheat": "cents/bushel",
        "milling wheat": "EUR/tonne",
        "sugar": "cents/lb",
        "palm oil": "MYR/tonne",
        "brent crude oil": "USD/barrel",
        "aluminum": "USD/tonne",
    }
    return mapping.get(commodity)


def _records_from_list(
    records: List[Dict[str, Any]],
    context: Dict[str, Any],
    series_type: str,
    key_text: Optional[str],
) -> List[Dict[str, Any]]:
    if not records:
        return []

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        commodity = _first_present(record, _COMMODITY_KEYS) or context.get("commodity")
        if commodity is None and key_text and key_text not in _TABLE_IGNORE_KEYS:
            commodity = key_text
        date_value = _first_present(record, _DATE_KEYS)
        price_value = _first_present(record, _VALUE_KEYS)
        if date_value is None or price_value is None:
            continue
        normalized_date = _normalize_date_value(date_value)
        normalized_price = _normalize_price_value(price_value)
        if normalized_date is None or normalized_price is None:
            continue
        canonical = _canonicalize_commodity(commodity)
        if canonical is None:
            continue
        grouped.setdefault(canonical, []).append(
            {
                "commodity": canonical,
                "date": normalized_date,
                "price": normalized_price,
                "currency": context.get("currency") or record.get("currency"),
                "unit": context.get("unit") or record.get("unit"),
            }
        )

    flattened: List[Dict[str, Any]] = []
    for points in grouped.values():
        flattened.extend(points)

    return flattened


def _looks_like_timeseries(records: List[Any]) -> bool:
    if not records or not isinstance(records, list):
        return False
    if len(records) == 0:
        return False
    sample = records[0]
    if not isinstance(sample, dict):
        return False
    keys = {k.lower() for k in sample.keys()}
    has_date = any(key in keys for key in _DATE_KEYS)
    has_value = any(key in keys for key in _VALUE_KEYS)
    return has_date and has_value


def _infer_series_type(text: str) -> str:
    lowered = (text or "").lower()
    if any(hint in lowered for hint in _SERIES_PROCUREMENT_HINTS):
        return "procurement"
    if any(hint in lowered for hint in _SERIES_MARKET_HINTS):
        return "market"
    return "unknown"


def _first_present(obj: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[Any]:
    for key in keys:
        if key in obj:
            return obj[key]
        upper = key.upper()
        if upper in obj:
            return obj[upper]
    return None


def _normalize_date_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        dt = pd.to_datetime(value, utc=True, errors="coerce")
    except Exception:
        return None
    if pd.isna(dt):
        return None
    return dt.date().isoformat()


def _normalize_price_value(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _run_async(coro_fn, *args, **kwargs):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_fn(*args, **kwargs))

    result: Dict[str, Any] = {}
    error: Dict[str, BaseException] = {}

    def runner():
        loop = None
        try:
            if os.name == "nt" and hasattr(asyncio, "ProactorEventLoop"):
                loop = asyncio.ProactorEventLoop()
            else:
                loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result["value"] = loop.run_until_complete(coro_fn(*args, **kwargs))
        except Exception as exc:
            error["value"] = exc
        finally:
            if loop is not None:
                loop.close()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()

    if "value" in error:
        raise error["value"]
    return result.get("value")


def write_dataset_csv(dataset: Dict[str, Any], output_dir: str) -> Dict[str, str]:
    logger.info("write_dataset_csv.start output_dir=%s", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    market_path = os.path.join(output_dir, "market_prices.csv")
    procurement_path = os.path.join(output_dir, "procurement_prices.csv")
    meta_path = os.path.join(output_dir, "meta.json")
    news_path = os.path.join(output_dir, "news.json")

    market_df = dataset.get("market", pd.DataFrame())
    procurement_df = dataset.get("procurement", pd.DataFrame())

    market_df.to_csv(market_path, index=False)
    procurement_df.to_csv(procurement_path, index=False)

    meta = dataset.get("meta", {})
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    news_items = dataset.get("news", [])
    with open(news_path, "w", encoding="utf-8") as handle:
        json.dump(news_items, handle, indent=2)

    logger.info(
        "write_dataset_csv.done market_rows=%s procurement_rows=%s",
        len(market_df),
        len(procurement_df),
    )
    return {
        "market": market_path,
        "procurement": procurement_path,
        "meta": meta_path,
        "news": news_path,
    }


def export_dataset(
    output_dir: str,
    fixture_path: Optional[str] = None,
    allow_live: bool = True,
) -> Dict[str, str]:
    logger.info("export_dataset.start output_dir=%s fixture=%s allow_live=%s", output_dir, fixture_path, allow_live)
    dataset = load_dataset(fixture_path=fixture_path, allow_live=allow_live)
    exported = write_dataset_csv(dataset, output_dir)
    logger.info("export_dataset.done output_dir=%s", output_dir)
    return exported


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    parser = argparse.ArgumentParser(description="Crawl the data source and export CSVs.")
    parser.add_argument("--output-dir", default="data", help="Output directory for CSV files.")
    parser.add_argument("--fixture", default=None, help="Path to a JSON capture fixture.")
    parser.add_argument("--no-live", action="store_true", help="Disable live crawling.")
    args = parser.parse_args()

    exported = export_dataset(
        output_dir=args.output_dir,
        fixture_path=args.fixture,
        allow_live=not args.no_live,
    )
    logger.info("exported csvs: %s", exported)

