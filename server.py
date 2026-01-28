import logging

from fastapi import FastAPI
from pydantic import BaseModel

from agent import agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("commodity_bot.server")

app = FastAPI(title="Commodity Intelligence Chatbot")

sessions = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/health")
def health():
    logger.info("health.check")
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    logger.info("chat.request session_id=%s", request.session_id)
    response = agent.chat(request.session_id, request.message, sessions)
    logger.info("chat.response session_id=%s", request.session_id)
    return response
