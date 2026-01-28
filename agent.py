import json
import logging
import os
import uuid

import requests

from tools import run_tool, stringify_tool_result, tool_schemas

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "3600"))

logger = logging.getLogger("commodity_bot.agent")

SYSTEM_PROMPT = """You are a Commodity Intelligence Chatbot.
Hard rules:
1) Respond ONLY about the commodity mentioned by the user. Do not include multiple commodities unless explicitly requested.
2) For ANY numeric facts (prices, percent changes, variances, forecasts, scenario deltas), you MUST call tools. Never guess numbers.
3) Ask ONE concise clarifying question only if required parameters are missing (unit/currency/market/commodity ambiguity/date range/procurement window).
4) Every response must include 1-3 suggested follow-up questions aligned to the user's intent.

Output format:
When you are done, respond with valid JSON:
{"answer_text": "...", "follow_ups": ["...","..."]}
Do not include any other keys.
"""


class Agent:
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.base_url = OLLAMA_URL.rstrip("/")
        self.tools = tool_schemas()

    def _ollama_ping(self):
        logger.info("ollama_ping.start")
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            logger.info("ollama_ping.response status=%s", response.status_code)
            response.raise_for_status()
            logger.info("ollama_ping.done")
            return True
        except requests.exceptions.RequestException:
            logger.exception("ollama_ping.error")
            return False

    def _ollama_chat(self, messages):
        logger.info("ollama_chat.start")
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": self.tools,
            "stream": False,
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=(5, OLLAMA_TIMEOUT),
            )
            logger.info("ollama_chat.response status=%s", response.status_code)
            response.raise_for_status()
            message = response.json()["message"]
            logger.info("ollama_chat.done")
            return message
        except requests.exceptions.RequestException as exc:
            logger.exception("ollama_chat.error")
            raise RuntimeError(
                "Ollama request failed. Ensure Ollama is running and the model is available."
            ) from exc

    def _parse_json_response(self, content: str, fallback_followups):
        try:
            data = json.loads(content)
            answer_text = data.get("answer_text", "").strip()
            follow_ups = data.get("follow_ups", [])
            if not isinstance(follow_ups, list):
                follow_ups = fallback_followups
            follow_ups = [str(item).strip() for item in follow_ups if str(item).strip()]
            if not follow_ups:
                follow_ups = fallback_followups
            return answer_text or content, follow_ups
        except json.JSONDecodeError:
            return content.strip(), fallback_followups

    def _fallback_followups(self, message: str):
        msg = message.lower()
        if "trend" in msg or "up" in msg or "down" in msg:
            return [
                "Do you want a short news summary behind the move?",
                "Compare procurement prices versus market for the same period?",
            ]
        if "forecast" in msg or "next month" in msg:
            return [
                "Estimate the cost risk if prices rise?",
                "Extend the forecast to a longer horizon?",
            ]
        if "procurement" in msg and "market" in msg:
            return [
                "How much savings did procurement capture?",
                "How long did procurement stay advantaged?",
            ]
        if "today" in msg:
            return [
                "Compare yesterday close vs today?",
                "Show a seven-day trend?",
            ]
        return [
            "Compare last month vs this month?",
            "How does procurement compare to market?",
        ]

    def chat(self, session_id: str, message: str, sessions: dict):
        if not session_id:
            session_id = str(uuid.uuid4())
        if session_id not in sessions:
            sessions[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

        logger.info("chat.start session_id=%s", session_id)
        sessions[session_id].append({"role": "user", "content": message})
        tool_trace = []

        if not self._ollama_ping():
            logger.info("chat.ollama_unavailable session_id=%s", session_id)
            return {
                "session_id": session_id,
                "answer_text": "Ollama is unreachable at http://localhost:11434.",
                "follow_ups": [
                    "Is Ollama running and the model pulled?",
                    "Want to retry after starting Ollama?",
                ],
                "tool_trace": tool_trace,
            }

        while True:
            try:
                assistant_message = self._ollama_chat(sessions[session_id])
            except Exception as exc:
                logger.info("chat.ollama_failed session_id=%s", session_id)
                return {
                    "session_id": session_id,
                    "answer_text": str(exc),
                    "follow_ups": [
                        "Do you want to retry once Ollama is running?",
                        "Should I answer using only procurement data?",
                    ],
                    "tool_trace": tool_trace,
                }
            tool_calls = assistant_message.get("tool_calls") or []
            sessions[session_id].append(
                {
                    "role": "assistant",
                    "content": assistant_message.get("content", ""),
                    "tool_calls": tool_calls,
                }
            )
            if not tool_calls:
                fallback_followups = self._fallback_followups(message)
                answer_text, follow_ups = self._parse_json_response(
                    assistant_message.get("content", ""), fallback_followups
                )
                logger.info("chat.done session_id=%s", session_id)
                return {
                    "session_id": session_id,
                    "answer_text": answer_text,
                    "follow_ups": follow_ups[:3],
                    "tool_trace": tool_trace,
                }

            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name")
                arguments_raw = fn.get("arguments") or "{}"
                try:
                    arguments = json.loads(arguments_raw)
                except json.JSONDecodeError:
                    arguments = {}
                logger.info("tool.start session_id=%s tool=%s", session_id, name)
                result = run_tool(name, arguments)
                logger.info("tool.done session_id=%s tool=%s", session_id, name)
                tool_trace.append({"tool": name, "arguments": arguments, "result": result})
                sessions[session_id].append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": stringify_tool_result(result),
                    }
                )


agent = Agent()

