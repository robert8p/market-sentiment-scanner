import os
import time
import math
import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

APP_NAME = "Market Sentiment Scanner"
APP_VERSION = "v8 (no-yahoo, render-safe, heartbeat)"

# -----------------------------
# Config (env vars)
# -----------------------------
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()

PRICE_INTERVAL = os.getenv("PRICE_INTERVAL", "5min")         # Twelve Data interval
OUTPUTSIZE = int(os.getenv("OUTPUTSIZE", "180"))             # candles to fetch per symbol
PRICE_REFRESH_SECONDS = int(os.getenv("PRICE_REFRESH_SECONDS", "600"))
PRICE_REQUEST_SPACING_SECONDS = float(os.getenv("PRICE_REQUEST_SPACING_SECONDS", "1.5"))
HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "20"))
MAX_HTTP_RETRIES = int(os.getenv("MAX_HTTP_RETRIES", "4"))

NEWS_REFRESH_SECONDS = int(os.getenv("NEWS_REFRESH_SECONDS", "1800"))
NEWS_REQUEST_SPACING_SECONDS = float(os.getenv("NEWS_REQUEST_SPACING_SECONDS", "2.0"))
NEWS_REQUESTS_PER_CYCLE = int(os.getenv("NEWS_REQUESTS_PER_CYCLE", "2"))
NEWS_IMPACT_SCALE = float(os.getenv("NEWS_IMPACT_SCALE", "0.25"))
NEWS_PREDICT_SCALE = float(os.getenv("NEWS_PREDICT_SCALE", "0.25"))

SYMBOLS_OVERRIDE = os.getenv("SYMBOLS_OVERRIDE", "").strip()

# -----------------------------
# Watchlist (safe proxies; no Yahoo-only symbols like ^VIX, ^TNX)
# -----------------------------
DEFAULT_SYMBOLS = [
    # Macro / Risk-on-off
    {"symbol": "SPY", "name": "S&P 500", "group": "equities", "subgroup": "index"},
    {"symbol": "QQQ", "name": "Nasdaq 100", "group": "equities", "subgroup": "index"},
    {"symbol": "IWM", "name": "Russell 2000", "group": "equities", "subgroup": "index"},
    {"symbol": "TLT", "name": "US 20+Y Treasuries (proxy)", "group": "rates", "subgroup": "bonds"},
    {"symbol": "VIXY", "name": "VIX Short-Term Futures (proxy)", "group": "volatility", "subgroup": "vix-proxy"},

    # Equity sectors (SPDR)
    {"symbol": "XLB", "name": "Materials", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLE", "name": "Energy", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLF", "name": "Financials", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLI", "name": "Industrials", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLK", "name": "Technology", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLP", "name": "Consumer Staples", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLU", "name": "Utilities", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLV", "name": "Healthcare", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLY", "name": "Consumer Discretionary", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLC", "name": "Communication Services", "group": "equities", "subgroup": "sector"},
    {"symbol": "XLRE", "name": "Real Estate", "group": "equities", "subgroup": "sector"},

    # Commodities (ETF proxies)
    {"symbol": "USO", "name": "Crude Oil (proxy)", "group": "commodities", "subgroup": "energy"},
    {"symbol": "UNG", "name": "Natural Gas (proxy)", "group": "commodities", "subgroup": "energy"},
    {"symbol": "GLD", "name": "Gold (proxy)", "group": "commodities", "subgroup": "metals"},
    {"symbol": "SLV", "name": "Silver (proxy)", "group": "commodities", "subgroup": "metals"},
    {"symbol": "CPER", "name": "Copper (proxy)", "group": "commodities", "subgroup": "metals"},
    {"symbol": "CORN", "name": "Corn (proxy)", "group": "commodities", "subgroup": "agriculture"},
    {"symbol": "SOYB", "name": "Soybeans (proxy)", "group": "commodities", "subgroup": "agriculture"},
    {"symbol": "WEAT", "name": "Wheat (proxy)", "group": "commodities", "subgroup": "agriculture"},

    # Crypto (Coinbase public candles; no Yahoo)
    {"symbol": "BTC-USD", "name": "Bitcoin", "group": "crypto", "subgroup": "majors", "provider": "coinbase"},
    {"symbol": "ETH-USD", "name": "Ethereum", "group": "crypto", "subgroup": "majors", "provider": "coinbase"},
    {"symbol": "SOL-USD", "name": "Solana", "group": "crypto", "subgroup": "majors", "provider": "coinbase"},
]

# -----------------------------
# Indicators
# -----------------------------
def ema(values: List[float], period: int) -> Optional[float]:
    if len(values) < period:
        return None
    k = 2 / (period + 1)
    e = values[0]
    for v in values[1:]:
        e = v * k + e * (1 - k)
    return e

def rsi(values: List[float], period: int = 14) -> Optional[float]:
    if len(values) < period + 1:
        return None
    gains = []
    losses = []
    start = len(values) - (period + 1)
    for i in range(start + 1, start + 1 + period):
        delta = values[i] - values[i - 1]
        if delta >= 0:
            gains.append(delta)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(-delta)
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))

def pct_change(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return (a / b) - 1.0

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

# -----------------------------
# Providers
# -----------------------------
class TwelveDataClient:
    def __init__(self, api_key: str):
        self.api_key = api_key

    async def time_series(self, client: httpx.AsyncClient, symbol: str, interval: str, outputsize: int, exchange: Optional[str] = None) -> Tuple[List[int], List[float]]:
        url = "https://api.twelvedata.com/time_series"
        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": str(outputsize),
            "apikey": self.api_key,
            "format": "JSON",
        }
        if exchange:
            params["exchange"] = exchange
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(data.get("message", "Twelve Data error"))
        values = data.get("values") or []
        values = list(reversed(values))  # oldest-first
        ts: List[int] = []
        closes: List[float] = []
        for row in values:
            dt_str = row.get("datetime")
            close = row.get("close")
            if dt_str is None or close is None:
                continue
            try:
                t = int(time.mktime(time.strptime(dt_str, "%Y-%m-%d %H:%M:%S")))
                c = float(close)
            except Exception:
                continue
            ts.append(t)
            closes.append(c)
        if len(closes) < 60:
            raise RuntimeError("Insufficient candles from Twelve Data")
        return ts, closes

class CoinbaseClient:
    async def candles_5m(self, client: httpx.AsyncClient, product: str, limit: int = 180) -> Tuple[List[int], List[float]]:
        url = f"https://api.exchange.coinbase.com/products/{product}/candles"
        params = {"granularity": "300"}
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or len(data) == 0:
            raise RuntimeError("No candles from Coinbase")
        rows = list(reversed(data))[-limit:]
        ts = [int(row[0]) for row in rows if len(row) >= 5]
        closes = [float(row[4]) for row in rows if len(row) >= 5]
        if len(closes) < 60:
            raise RuntimeError("Insufficient candles from Coinbase")
        return ts, closes

# -----------------------------
# Alpha Vantage news sentiment (optional)
# -----------------------------
class AlphaVantageNews:
    async def news_sentiment(self, client: httpx.AsyncClient, tickers: str) -> float:
        if not ALPHAVANTAGE_API_KEY:
            return 0.0
        url = "https://www.alphavantage.co/query"
        params = {"function": "NEWS_SENTIMENT", "tickers": tickers, "apikey": ALPHAVANTAGE_API_KEY, "limit": "50"}
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and ("Note" in data or "Information" in data):
            return 0.0
        feed = data.get("feed", []) if isinstance(data, dict) else []
        if not feed:
            return 0.0
        scores = []
        for item in feed[:25]:
            s = item.get("overall_sentiment_score")
            try:
                scores.append(float(s))
            except Exception:
                continue
        if not scores:
            return 0.0
        return float(clamp(sum(scores) / len(scores), -1.0, 1.0))

# -----------------------------
# Sentiment engine
# -----------------------------
def compute_sentiment(ts: List[int], closes: List[float], news_s: float = 0.0) -> Dict[str, Any]:
    c = closes[-1]
    r60 = pct_change(c, closes[-13]) if len(closes) >= 13 else 0.0
    r240 = pct_change(c, closes[-49]) if len(closes) >= 49 else 0.0

    e20 = ema(closes[-80:], 20)
    e50 = ema(closes[-120:], 50)
    trend = 0.0
    if e20 is not None and e50 is not None:
        trend = 1.0 if e20 > e50 else -1.0

    rsi14 = rsi(closes, 14) or 50.0
    rsi_z = (rsi14 - 50.0) / 50.0

    score = 0.0
    score += clamp(r60 * 300.0, -1.0, 1.0) * 0.35
    score += clamp(r240 * 200.0, -1.0, 1.0) * 0.25
    score += trend * 0.25
    score += clamp(rsi_z, -1.0, 1.0) * 0.15

    score = clamp(score + (news_s * NEWS_IMPACT_SCALE), -1.0, 1.0)

    if score > 0.20:
        label = "bull"
    elif score < -0.20:
        label = "bear"
    else:
        label = "neutral"

    pred_raw = (r60 * 0.55) + (r240 * 0.25) + (trend * 0.002) + (news_s * 0.01 * NEWS_PREDICT_SCALE)

    returns = []
    for i in range(max(1, len(closes) - 49), len(closes)):
        returns.append(pct_change(closes[i], closes[i - 1]))
    vol = 0.0
    if returns:
        mean = sum(returns) / len(returns)
        var = sum((x - mean) ** 2 for x in returns) / max(1, len(returns) - 1)
        vol = math.sqrt(var)

    pred = pred_raw * (1.0 / (1.0 + 50.0 * vol))
    pred = clamp(pred, -0.05, 0.05)

    if pred > 0.002:
        pred_dir = "up"
    elif pred < -0.002:
        pred_dir = "down"
    else:
        pred_dir = "flat"

    pred_score = clamp(score + clamp(pred * 40.0, -0.3, 0.3), -1.0, 1.0)
    if pred_score > 0.20:
        pred_label = "bull"
    elif pred_score < -0.20:
        pred_label = "bear"
    else:
        pred_label = "neutral"

    confidence = float(clamp(0.45 + abs(pred) * 8.0 + abs(score) * 0.35 - vol * 6.0, 0.05, 0.92))

    return {
        "last_close": c,
        "r60": r60,
        "r240": r240,
        "ema20": e20,
        "ema50": e50,
        "rsi14": rsi14,
        "score": score,
        "label": label,
        "pred_240m_return": pred,
        "pred_240m_dir": pred_dir,
        "pred_label": pred_label,
        "confidence": confidence,
    }

# -----------------------------
# App state
# -----------------------------
@dataclass
class RowState:
    symbol: str
    name: str
    group: str
    subgroup: str
    provider: str
    exchange: Optional[str] = None
    updated_at: float = 0.0
    ok: bool = False
    error: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    news_sentiment: float = 0.0
    news_updated_at: float = 0.0

def load_symbols() -> List[Dict[str, Any]]:
    if SYMBOLS_OVERRIDE:
        try:
            import json
            arr = json.loads(SYMBOLS_OVERRIDE)
            if isinstance(arr, list) and arr:
                return arr
        except Exception:
            pass
    return DEFAULT_SYMBOLS

SYMBOLS = load_symbols()

STATE: Dict[str, RowState] = {}
for s in SYMBOLS:
    sym = s.get("symbol")
    if not sym:
        continue
    STATE[sym] = RowState(
        symbol=sym,
        name=s.get("name", sym),
        group=s.get("group", "other"),
        subgroup=s.get("subgroup", "other"),
        provider=s.get("provider", "twelvedata"),
        exchange=s.get("exchange"),
    )

td = TwelveDataClient(TWELVEDATA_API_KEY) if TWELVEDATA_API_KEY else None
cb = CoinbaseClient()
av = AlphaVantageNews()

ENGINE_STATUS: Dict[str, Any] = {
    'price': {
        'started_at': 0.0,
        'last_heartbeat': 0.0,
        'current_symbol': None,
        'cycle_ms': None,
        'cycles': 0,
        'last_error': None,
    },
    'news': {
        'started_at': 0.0,
        'last_heartbeat': 0.0,
        'current_symbol': None,
        'cycles': 0,
        'last_error': None,
    },
}


async def _safe_sleep(seconds: float) -> None:
    try:
        await asyncio.sleep(seconds)
    except asyncio.CancelledError:
        raise


def _touch(engine: str, **kwargs) -> None:
    d = ENGINE_STATUS.get(engine)
    if not d:
        return
    d['last_heartbeat'] = time.time()
    for k, v in kwargs.items():
        d[k] = v


async def fetch_with_retries(fn, *args, **kwargs):
    last_err = None
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            await _safe_sleep(min(10.0, (2 ** (attempt - 1)) * 0.8))
    raise last_err

def coinbase_product_from_symbol(sym: str) -> str:
    return sym

async def price_refresh_loop():
    ENGINE_STATUS['price']['started_at'] = time.time()
    timeout = httpx.Timeout(HTTP_TIMEOUT_SECONDS)
    while True:
        try:
            async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}) as client:
                while True:
                    cycle_start = time.time()
                    _touch('price', current_symbol=None)
                    for sym, st in STATE.items():
                        _touch('price', current_symbol=sym)
                        try:
                            if st.provider == 'coinbase':
                                product = coinbase_product_from_symbol(sym)
                                ts, closes = await fetch_with_retries(cb.candles_5m, client, product, OUTPUTSIZE)
                            else:
                                if not td:
                                    raise RuntimeError('Missing TWELVEDATA_API_KEY')
                                ts, closes = await fetch_with_retries(td.time_series, client, sym, PRICE_INTERVAL, OUTPUTSIZE, st.exchange)

                            st.data = compute_sentiment(ts, closes, st.news_sentiment)
                            st.ok = True
                            st.error = None
                            st.updated_at = time.time()
                        except Exception as e:
                            st.ok = False
                            st.error = str(e)
                            st.updated_at = time.time()
                        await _safe_sleep(PRICE_REQUEST_SPACING_SECONDS)

                    cycle_ms = int((time.time() - cycle_start) * 1000)
                    ENGINE_STATUS['price']['cycles'] += 1
                    ENGINE_STATUS['price']['cycle_ms'] = cycle_ms
                    _touch('price', current_symbol=None, last_error=None)
                    sleep_s = max(1.0, PRICE_REFRESH_SECONDS - (time.time() - cycle_start))
                    await _safe_sleep(sleep_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            ENGINE_STATUS['price']['last_error'] = repr(e)
            _touch('price', current_symbol=None)
            # backoff and retry creating a client
            await _safe_sleep(5.0)
            continue



async def news_refresh_loop():
    ENGINE_STATUS['news']['started_at'] = time.time()
    _touch('news', current_symbol=None)

    if not ALPHAVANTAGE_API_KEY:
        while True:
            await _safe_sleep(3600)

    timeout = httpx.Timeout(HTTP_TIMEOUT_SECONDS)
    while True:
        try:
            async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}) as client:
                keys = list(STATE.keys())
                idx = 0
                while True:
                    for _ in range(NEWS_REQUESTS_PER_CYCLE):
                        if not keys:
                            break
                        sym = keys[idx % len(keys)]
                        idx += 1
                        st = STATE[sym]
                        _touch('news', current_symbol=sym)
                        if time.time() - st.news_updated_at < NEWS_REFRESH_SECONDS:
                            continue
                        try:
                            ticker = sym
                            if ticker.endswith('-USD'):
                                ticker = ticker.split('-')[0]
                            s = await fetch_with_retries(av.news_sentiment, client, ticker)
                            st.news_sentiment = float(clamp(s, -1.0, 1.0))
                            st.news_updated_at = time.time()
                        except Exception as e:
                            ENGINE_STATUS['news']['last_error'] = str(e)
                            st.news_updated_at = time.time()
                        await _safe_sleep(NEWS_REQUEST_SPACING_SECONDS)

                    _touch('news', current_symbol=None, last_error=None)
                    ENGINE_STATUS['news']['cycles'] += 1
                    await _safe_sleep(10)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            ENGINE_STATUS['news']['last_error'] = repr(e)
            _touch('news', current_symbol=None)
            await _safe_sleep(10.0)
            continue


# -----------------------------
# FastAPI app
# -----------------------------
app: FastAPI  # declared below
@asynccontextmanager
async def lifespan(app: FastAPI):
    # start background loops
    app.state.price_task = asyncio.create_task(price_refresh_loop())
    app.state.news_task = asyncio.create_task(news_refresh_loop())
    yield
    # graceful shutdown
    for t in (app.state.price_task, app.state.news_task):
        try:
            t.cancel()
        except Exception:
            pass
    await asyncio.gather(app.state.price_task, app.state.news_task, return_exceptions=True)


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(__import__("pathlib").Path(__file__).parent / "static")), name="static")

templates = Environment(
    loader=FileSystemLoader(str(__import__("pathlib").Path(__file__).parent / "templates")),
    autoescape=select_autoescape(["html", "xml"]),
)

@app.get("/health")
async def health():
    now = time.time()
    total = len(STATE)
    updated = sum(1 for st in STATE.values() if st.updated_at)
    ok = sum(1 for st in STATE.values() if st.ok)
    err = sum(1 for st in STATE.values() if st.error)

    def ago(ts: float) -> Optional[int]:
        if not ts:
            return None
        return int(max(0, now - ts))

    engine = {
        'price': {
            **ENGINE_STATUS.get('price', {}),
            'heartbeat_ago_s': ago(ENGINE_STATUS.get('price', {}).get('last_heartbeat', 0.0)),
        },
        'news': {
            **ENGINE_STATUS.get('news', {}),
            'heartbeat_ago_s': ago(ENGINE_STATUS.get('news', {}).get('last_heartbeat', 0.0)),
        },
    }

    return {
        'status': 'ok',
        'app': APP_NAME,
        'version': APP_VERSION,
        'has_twelvedata': bool(TWELVEDATA_API_KEY),
        'has_alphavantage': bool(ALPHAVANTAGE_API_KEY),
        'counts': {
            'total': total,
            'updated': updated,
            'ok': ok,
            'errors': err,
        },
        'engine': engine,
    }

def rows_payload() -> Dict[str, Any]:
    rows = []
    errors = []
    now = time.time()
    for sym, st in STATE.items():
        row = {
            "symbol": st.symbol,
            "name": st.name,
            "group": st.group,
            "subgroup": st.subgroup,
            "provider": st.provider,
            "label": None,
            "score": None,
            "pred_240m_dir": None,
            "pred_240m_return": None,
            "pred_label": None,
            "confidence": None,
            "ok": st.ok,
            "updated_ago_s": int(max(0, now - st.updated_at)) if st.updated_at else None,
            "error": st.error,
            "news_sentiment": st.news_sentiment,
            "news_updated_ago_s": int(max(0, now - st.news_updated_at)) if st.news_updated_at else None,
        }
        if st.data:
            row.update(st.data)
        rows.append(row)
        if st.error:
            errors.append(f"{sym} — {st.error}")
    return {"rows": rows, "errors": errors, "generated_at": now, "engine": ENGINE_STATUS}

@app.get("/api/summary")
async def api_summary():
    return JSONResponse(rows_payload())

@app.head("/")
async def head_root():
    return Response(status_code=200)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    payload = rows_payload()
    tpl = templates.get_template("index.html")
    html = tpl.render(
        app_name=APP_NAME,
        version=APP_VERSION,
        rows=payload["rows"],
        errors=payload["errors"],
        has_twelvedata=bool(TWELVEDATA_API_KEY),
        has_alphavantage=bool(ALPHAVANTAGE_API_KEY),
        warmup=(sum(1 for st in STATE.values() if st.updated_at) == 0),
        engine=ENGINE_STATUS,
        now=time.time(),
    )
    return HTMLResponse(html)
