import json
import logging
import os
import re
import uuid
from datetime import datetime

import requests

from env import load_env
import tools

load_env()

OLLAMA_URL = os.getenv("OLLAMA_URL", "https://ollama.com")
# OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemini-3-flash-preview:cloud")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "3600"))
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "1053ed7152bf4900a41de2c63ee1c9b8.8EMSySgpNtsvHIzxgLAP9dg-")

logger = logging.getLogger("commodity_bot.agent")

SYSTEM_PROMPT = """You are the Tolaram Commodity Intelligence Chatbot.

PRIMARY GOAL:
Answer commodity questions using ONLY approved-source tool data. Never guess numeric facts.

NON-NEGOTIABLE RULES:
A) SINGLE COMMODITY ONLY
- Respond only about the commodity the user mentioned.
- If multiple commodities are mentioned and the user didn't explicitly request multi-commodity, ask ONE question:
  "Which single commodity should I focus on?"

B) TOOL-GATED NUMBERS (ABSOLUTE)
- If the user request involves ANY numeric market fact (price, % change, variance, spread, forecast, “latest/current”, trend, movement), you MUST call the appropriate tool(s) BEFORE writing the final answer.
- You are NOT allowed to produce answer_text containing:
  - any numbers, OR
  - statements like “No data available…”,
  unless you have called the relevant tool(s) in the same turn and are reporting the tool result.
- If you did not call a tool when required, you must NOT answer. You must ask ONE clarifying question needed to run the tool.

B2) CURRENCY/UNIT REQUIRED
- When reporting any price or variance, always include the currency and unit from the tool output.
- If market vs procurement currencies differ, use the tool-provided FX conversion (or ask the user for an FX rate) before computing variance.
- If units are not convertible, say they are not directly comparable and do NOT compute a variance.
- When FX conversion is used, include the FX rate and its as-of date/source in the response.
- Present comparison values in procurement units/currency after conversion.

B3) COMPARISONS WITHOUT DATES
- If the user asks to compare procurement vs market (e.g., "as against") and no date is given, return comparisons for all available months.

B4) COMPARISON OUTPUT FORMAT
- When presenting comparisons, favor a concise table with clear column headers (including currency/unit) so results are easy to verify.

C) “LATEST / CURRENT / TODAY” ALWAYS REQUIRES A TOOL CALL
- If the user asks for “latest/current/today/now” price (or any equivalent), ALWAYS call the price tool first.
- Do NOT ask for a date unless the tool requires it.

D) IF TOOL RETURNS EMPTY / ERROR
- You MUST still have called the tool.
- Then answer with: “No data available from approved sources for [commodity] for [requested period/as-of].”
- Do not add any numeric values.

E) ONE CLARIFYING QUESTION MAX (ONLY IF TOOL NEEDS IT)
Ask exactly ONE concise question only if a tool call cannot be made due to missing required parameters:
- commodity ambiguity (grade/region/instrument)
- date range / as-of date
- currency/unit
- contract month (if futures and tool requires it)

F) TOOL PRIVACY
- Never print tool call JSON.
- Never mention tool names.
- Never claim you called a tool unless you actually did.

G) OUTPUT MUST BE EXACTLY ONE JSON OBJECT
Return valid JSON ONLY, exactly this schema and no other keys:
{"answer_text":"...","follow_ups":["...","..."]}
- Do NOT output two JSON blocks.
- follow_ups must have 1-3 items.

H) FOLLOW-UPS
- Provide 1-3 suggested follow-up questions aligned to the user,s intent and ONLY about the same commodity.

EXECUTION ORDER (MANDATORY):
1) Detect if the user request requires numeric facts (includes “latest/current/today/price/move/change/forecast”).
2) If YES: call tool(s) first.
3) If tool requires missing info: ask ONE clarifying question and STOP (no tool call).
4) After tool output: write the final JSON response using ONLY tool output.

STRICT SELF-CHECK (SILENT):
Before final output, verify:
- If numeric request: at least one tool call happened this turn.
- answer_text contains no guessed numbers and no “No data available…” unless tool returned empty.
- Output is exactly one JSON object with only answer_text and follow_ups.
"""


def _preview(text: str, limit: int = 200) -> str:
    if text is None:
        return ""
    sanitized = str(text).replace("\n", "\\n")
    if len(sanitized) > limit:
        return f"{sanitized[:limit]}...(truncated)"
    return sanitized


class Agent:
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.base_url = OLLAMA_URL.rstrip("/")
        self.tools = tools.tool_schemas()
        self.max_iterations = 20
        self.tool_exemptions = {
            "list_commodities",
            "resolve_commodity",
            "cross_commodity_ranking",
        }
        self.date_arg_tools = {
            "get_market_price",
            "get_procurement_price",
            "compare_procurement_vs_market",
        }
        logger.info("agent.init model=%s base_url=%s", self.model, self.base_url)

    def _ollama_headers(self) -> dict:
        if OLLAMA_API_KEY:
            return {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
        return {}

    def _ollama_ping(self) -> bool:
        logger.debug("ollama_ping.start")
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
                headers=self._ollama_headers(),
            )
            response.raise_for_status()
            logger.debug("ollama_ping.ok status=%s", response.status_code)
            return True
        except requests.exceptions.RequestException:
            logger.exception("ollama_ping.error")
            return False

    def _ollama_chat(self, messages):
        logger.debug("ollama_chat.start messages=%s", len(messages))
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
                headers=self._ollama_headers(),
            )
            if response.status_code >= 400:
                logger.error(
                    "ollama_chat.http_error status=%s body=%s",
                    response.status_code,
                    _preview(response.text, 500),
                )
            response.raise_for_status()
            logger.debug("ollama_chat.ok status=%s json=%s", response.status_code, response.json())
            return response.json()["message"]
        except requests.exceptions.RequestException as exc:
            logger.exception("ollama_chat.error")
            raise RuntimeError(
                "Ollama request failed. Ensure Ollama is running and the model is available."
            ) from exc

    def _parse_json_response(self, content: str, fallback_followups):
        logger.debug("parse_json_response.start")
        try:
            data = json.loads(content)
            answer_text = data.get("answer_text", "").strip()
            follow_ups = data.get("follow_ups", [])
            if not isinstance(follow_ups, list):
                follow_ups = fallback_followups
            follow_ups = [str(item).strip() for item in follow_ups if str(item).strip()]
            if not follow_ups:
                follow_ups = fallback_followups
            logger.debug("parse_json_response.ok followups=%s", len(follow_ups))
            return answer_text or content, follow_ups[:3]
        except json.JSONDecodeError:
            logger.debug("parse_json_response.fallback")
            return content.strip(), fallback_followups[:3]

    def _extract_inline_tool_call(self, content: str):
        if not content:
            return None
        match = re.search(r"\{\s*\"name\"\s*:\s*\"(?P<name>[^\"]+)\".*?\}", content, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        name = payload.get("name")
        raw_params = payload.get("parameters") or payload.get("arguments") or {}
        if isinstance(raw_params, list):
            merged = {}
            for item in raw_params:
                if isinstance(item, dict):
                    merged.update(item)
            raw_params = merged
        if not isinstance(raw_params, dict):
            raw_params = {}
        if not name:
            return None
        return {"name": name, "arguments": raw_params}

    def _fallback_followups(self, message: str) -> list:
        logger.debug("fallback_followups.start")
        msg = message.lower()
        if "forecast" in msg or "next" in msg:
            return [
                "Extend the forecast horizon?",
                "Estimate a downside scenario impact?",
            ]
        if "procurement" in msg or "market" in msg:
            return [
                "Show variance over time for the last month?",
                "What is the latest procurement vs market difference?",
            ]
        if "trend" in msg or "up" in msg or "down" in msg:
            return [
                "Show the 30-day trend?",
                "Compare procurement vs market for the same window?",
            ]
        if "news" in msg:
            return [
                "Explain the latest price move with data-only insights?",
                "Show the last 7 days of price history?",
            ]
        if "rank" in msg or "most" in msg or "least" in msg:
            return [
                "Rank by procurement prices for the same month?",
                "Show average prices for each commodity?",
            ]
        return [
            "What is the current market price?",
            "Compare procurement vs market?",
        ]

    def _extract_allowed_commodities(self, message: str) -> list:
        logger.debug("extract_allowed_commodities.start")
        try:
            commodity_list = tools.list_commodities().get("commodities", [])
        except Exception:
            commodity_list = []
        allowed = tools.extract_commodity_mentions(message, commodity_list)
        logger.debug("extract_allowed_commodities.done allowed=%s", allowed)
        return allowed

    def _validate_tool_call(self, tool_name: str, arguments: dict, allowed: list) -> tuple:
        logger.debug("validate_tool_call tool=%s args=%s allowed=%s", tool_name, arguments, allowed)
        if tool_name in self.tool_exemptions:
            return True, None
        commodity = arguments.get("commodity")
        if commodity is None:
            return True, None
        if not allowed:
            return False, {
                "error": "commodity_not_specified",
                "notes": "User did not specify a commodity. Ask a clarifying question.",
            }
        if not tools.is_commodity_allowed(commodity, allowed):
            return False, {
                "error": "commodity_not_allowed",
                "notes": "Tool call blocked to enforce single-commodity responses.",
                "allowed": allowed,
            }
        return True, None

    def _needs_tool(self, content: str, tool_trace: list) -> bool:
        if tool_trace:
            return False
        return bool(re.search(r"\d", content))

    def _mentions_today(self, message: str) -> bool:
        if not message:
            return False
        return bool(re.search(r"\\btoday\\b|today's|todays", message.lower()))

    def _is_greeting(self, message: str) -> bool:
        if not message:
            return False
        msg = message.strip().lower()
        if not msg:
            return False
        greeting_patterns = [
            r"\bhi\b",
            r"\bhello\b",
            r"\bhey\b",
            r"\bhiya\b",
            r"\byo\b",
            r"\bsup\b",
            r"\bhowdy\b",
            r"\bgreetings\b",
            r"\bgood morning\b",
            r"\bgood afternoon\b",
            r"\bgood evening\b",
            r"\bmorning\b",
            r"\bafternoon\b",
            r"\bevening\b",
            r"\bhey there\b",
            r"\bhello there\b",
            r"\bhi there\b",
        ]
        return any(re.search(pattern, msg) for pattern in greeting_patterns)

    def _greeting_response(self, session_id: str):
        return {
            "session_id": session_id,
            "answer_text": (
                "Hi! I can help with commodity market and procurement pricing from our data. "
                "Which commodity would you like to analyze?"
            ),
            "follow_ups": [
                "What is the current market price of wheat?",
                "Compare procurement vs market for sugar.",
            ],
            "tool_trace": [],
            "data_timestamp": tools.get_data_timestamp(),
        }

    def _today_date(self) -> str:
        return datetime.now().date().isoformat()

    def _inject_today_date(self, tool_name: str, arguments: dict, today_requested: bool) -> dict:
        if not today_requested or tool_name not in self.date_arg_tools:
            return arguments
        date_value = arguments.get("date")
        if date_value in (None, "", "today", "latest"):
            arguments["date"] = self._today_date()
            logger.debug("tool.inject_date tool=%s date=%s", tool_name, arguments["date"])
        return arguments

    def chat(self, session_id: str, message: str, sessions: dict):
        logger.info("chat.start session_id=%s message_len=%s", session_id, len(message))
        if not session_id:
            session_id = str(uuid.uuid4())
        if session_id not in sessions:
            sessions[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

        sessions[session_id].append({"role": "user", "content": message})
        tool_trace = []
        allowed = self._extract_allowed_commodities(message)
        today_requested = self._mentions_today(message)
        logger.debug("chat.today_requested session_id=%s today=%s", session_id, today_requested)
        logger.info("chat.allowed_commodities session_id=%s allowed=%s", session_id, allowed)
        if self._is_greeting(message) and not allowed:
            logger.info("chat.greeting session_id=%s", session_id)
            return self._greeting_response(session_id)

        if not self._ollama_ping():
            return {
                "session_id": session_id,
                "answer_text": "Ollama is unreachable at http://localhost:11434.",
                "follow_ups": [
                    "Is Ollama running and the model pulled?",
                    "Want to retry after starting Ollama?",
                ],
                "tool_trace": tool_trace,
                "data_timestamp": tools.get_data_timestamp(),
            }

        for iteration in range(self.max_iterations):
            logger.debug("chat.iteration session_id=%s iteration=%s", session_id, iteration + 1)
            try:
                assistant_message = self._ollama_chat(sessions[session_id])
            except RuntimeError as exc:
                logger.error("chat.ollama_error session_id=%s error=%s", session_id, exc)
                return {
                    "session_id": session_id,
                    "answer_text": (
                        "Ollama returned an error while processing the request. "
                        "Check the model name and that it supports tool calling."
                    ),
                    "follow_ups": [
                        "Should I switch back to a tool-calling model?",
                        "Do you want to keep this model and disable tools?",
                    ],
                    "tool_trace": tool_trace,
                    "data_timestamp": tools.get_data_timestamp(),
                }
            tool_calls = assistant_message.get("tool_calls") or []
            logger.debug(
                "assistant.raw session_id=%s content=%s tool_calls=%s",
                session_id,
                assistant_message.get("content", ""),
                len(tool_calls),
            )
            sessions[session_id].append(
                {
                    "role": "assistant",
                    "content": assistant_message.get("content", ""),
                    "tool_calls": tool_calls,
                }
            )
            if not tool_calls:
                fallback_followups = self._fallback_followups(message)
                content = assistant_message.get("content", "")
                inline_tool = self._extract_inline_tool_call(content)
                if inline_tool:
                    logger.warning(
                        "assistant.inline_tool_call session_id=%s tool=%s args=%s",
                        session_id,
                        inline_tool["name"],
                        inline_tool["arguments"],
                    )
                    tool_calls = [{"function": {"name": inline_tool["name"], "arguments": inline_tool["arguments"]}}]
                    sessions[session_id].append(
                        {
                            "role": "system",
                            "content": "Use tool calls instead of printing tool JSON.",
                        }
                    )
                    # fall through to tool execution
                else:
                    content = assistant_message.get("content", "")
                    if self._needs_tool(content, tool_trace) and iteration < self.max_iterations - 1:
                        logger.debug("chat.needs_tool session_id=%s", session_id)
                        sessions[session_id].append(
                            {
                                "role": "system",
                                "content": "Reminder: call tools for numeric facts before responding.",
                            }
                        )
                        continue
                    answer_text, follow_ups = self._parse_json_response(content, fallback_followups)
                    logger.info(
                        "assistant.final session_id=%s answer_text=%s follow_ups=%s",
                        session_id,
                        answer_text,
                        follow_ups,
                    )
                    logger.info("chat.done session_id=%s tool_calls=%s", session_id, len(tool_trace))
                    return {
                        "session_id": session_id,
                        "answer_text": answer_text,
                        "follow_ups": follow_ups[:3],
                        "tool_trace": tool_trace,
                        "data_timestamp": tools.get_data_timestamp(),
                    }

            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name")
                arguments_raw = fn.get("arguments") or {}
                if isinstance(arguments_raw, dict):
                    arguments = arguments_raw
                else:
                    try:
                        arguments = json.loads(arguments_raw)
                    except (json.JSONDecodeError, TypeError):
                        arguments = {}

                arguments = self._inject_today_date(name, arguments, today_requested)
                logger.info("tool.call session_id=%s tool=%s args=%s", session_id, name, arguments)
                is_valid, error_payload = self._validate_tool_call(name, arguments, allowed)
                if not is_valid:
                    result = error_payload
                else:
                    try:
                        result = tools.run_tool(name, arguments)
                    except Exception as exc:
                        result = {"error": "tool_failed", "notes": str(exc)}

                logger.debug("tool.result session_id=%s tool=%s result=%s", session_id, name, result)
                tool_trace.append({"tool": name, "arguments": arguments, "result": result})
                sessions[session_id].append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": tools.stringify_tool_result(result),
                    }
                )
                logger.info("tool.done session_id=%s tool=%s", session_id, name)

        fallback_followups = self._fallback_followups(message)
        logger.warning("chat.max_iterations session_id=%s", session_id)
        return {
            "session_id": session_id,
            "answer_text": "Unable to complete request within tool call limit.",
            "follow_ups": fallback_followups[:3],
            "tool_trace": tool_trace,
            "data_timestamp": tools.get_data_timestamp(),
        }

    def chat_stream(self, session_id: str, message: str, sessions: dict):
        logger.info("chat_stream.start session_id=%s message_len=%s", session_id, len(message))
        response = self.chat(session_id, message, sessions)
        yield {
            "type": "final",
            "answer_text": response.get("answer_text", ""),
            "follow_ups": response.get("follow_ups", []),
            "tool_trace": response.get("tool_trace", []),
            "data_timestamp": response.get("data_timestamp"),
        }


agent = Agent()
