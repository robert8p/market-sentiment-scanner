# Market Sentiment Scanner (v6 - no Yahoo)

This build removes Yahoo Finance entirely to eliminate `query1.finance.yahoo.com` 429 throttling.

## Data sources
- **Prices / candles:** Twelve Data `time_series` for equities/ETFs/commodity proxies
- **Crypto candles:** Coinbase Exchange public candles (no API key)
- **News sentiment (optional):** Alpha Vantage `NEWS_SENTIMENT`

## Render env vars
- `TWELVEDATA_API_KEY` (required for non-crypto assets)
- `ALPHAVANTAGE_API_KEY` (optional)

## Endpoints
- `/` dashboard
- `/api/summary` JSON
- `/health` health

## Tuning
- `PRICE_REFRESH_SECONDS` (default 600)
- `PRICE_REQUEST_SPACING_SECONDS` (default 1.5)
- `SYMBOLS_OVERRIDE` JSON list to replace the watchlist


### Optional: specify exchange per symbol
If a ticker is ambiguous, set `exchange` in the watchlist item (via `SYMBOLS_OVERRIDE`). Example: `{"symbol":"VIXY","exchange":"NYSEARCA"}`.
