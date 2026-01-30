# Tolaram Commodity Intelligence Chatbot (Local MVP)

Local commodity chatbot that **only** uses data extracted from https://price-teal-gamma.vercel.app/ via a Playwright crawler. No external commodity or news APIs are used.

## Prerequisites
- Windows PowerShell
- Python 3.11+
- Ollama running locally at http://localhost:11434
- A tool-calling capable model available (default: `gemini-3-flash-preview:cloud`, override with `OLLAMA_MODEL`)

## Setup (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install
python crawler.py --output-dir data
```

## Run
```powershell
uvicorn server:app --reload --port 8000
```

In a second PowerShell window:
```powershell
streamlit run ui_streamlit.py
```

## Environment Variables
- `OLLAMA_MODEL` (default: gemini-3-flash-preview:cloud)
- `OLLAMA_URL` (default: http://localhost:11434)
- `OLLAMA_TIMEOUT` (seconds, default: 60)
- `OLLAMA_API_KEY` (optional; sent as Bearer token if your Ollama endpoint requires auth)
- `API_URL` (Streamlit -> FastAPI, default: http://localhost:8000)
- `DATA_CACHE_TTL_SECONDS` (default: 300)
- `DATA_DIR` (default: ./data)
- `CRAWLER_FIXTURE` (optional path to a capture fixture JSON)
- `CRAWLER_ALLOW_LIVE` (set to 0 to disable live crawling)
- `CRAWLER_TIMEOUT_MS` (default: 20000)
- `CRAWLER_MAX_JSON_BYTES` (default: 1048576)

## Demo Queries (UI)
1) "What is the current price of wheat?"
2) "Today's sugar price versus yesterday?"
3) "Show the 30-day price trend for wheat."
4) "Is wheat trending up or down over the last month?"
5) "Compare wheat procurement vs market for the latest date."
6) "Forecast wheat prices for the next month."
7) "Any news affecting wheat?"
8) "If wheat rises 10%, what's the cost impact for 500 mt?"
9) "Give me a management summary for wheat."
10) "Rank the most expensive commodity by market price this month."
11) "Compare wheat vs sugar this quarter."

## Demo cURL Commands
```powershell
curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"What is the current price of wheat?\"}"

curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"Compare wheat procurement vs market for the latest date.\"}"

curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"Forecast wheat prices for the next month.\"}"
```

## Notes
- Data is crawled **offline** into CSV files and cached for 5 minutes by default.
- Refresh data manually anytime: `python crawler.py --output-dir data`
- If no news feed is present on the source site, the bot will state that explicitly and provide data-only movement insights.
- If you see timeouts, ensure Playwright and Ollama are installed and running.
