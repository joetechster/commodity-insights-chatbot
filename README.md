# Commodity Intelligence Chatbot (Local MVP)

Local, offline-first commodity chatbot using Ollama tool calling, FastAPI, and Streamlit.

## Prerequisites
- Windows PowerShell
- Python 3.11+
- Ollama running locally at http://localhost:11434
- Model available: `qwen3` (or set `OLLAMA_MODEL`)

## Setup (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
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
- `OLLAMA_MODEL` (default: qwen3)
- `OLLAMA_URL` (default: http://localhost:11434)
- `OLLAMA_TIMEOUT` (seconds, default: 60)
- `API_URL` (for Streamlit, default: http://localhost:8000)

## Demo Queries (in the UI)
1) "What is the current price of wheat?"
2) "What's today's corn price versus yesterday?"
3) "Show the 30-day price trend for copper."
4) "Is soybeans trending up or down over the last month?"
5) "Compare wheat procurement vs market for the last 30 days."
6) "Forecast wheat prices for the next month."
7) "Any news driving aluminum prices this week?"
8) "If steel rises 10%, what's the cost impact for 500 mt?"
9) "Give me a worst-case scenario for corn next month."

## Demo cURL Commands
```powershell
curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"What is the current price of wheat?\"}"

curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"Compare wheat procurement vs market for the last 30 days.\"}"

curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"demo\",\"message\":\"Forecast wheat prices for the next month.\"}"
```

## Notes
- Market data and news are mocked for offline use. Tool seams live in `tools.py`.
- Procurement data is read from `procurement_prices.csv`.
- If you see a timeout in the UI, verify `uvicorn` is running and Ollama is available at `http://localhost:11434`.
