import logging
import os
import uuid

import requests
import streamlit as st

from env import load_env

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("commodity_bot.ui")

load_env()

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Tolaram Commodity Intelligence Chatbot", page_icon=":chart_with_upwards_trend:")
st.title("Tolaram Commodity Intelligence Chatbot")
st.caption("Data sourced from https://price-teal-gamma.vercel.app/")
logger.info("ui.start api_url=%s", API_URL)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "data_timestamp" not in st.session_state:
    st.session_state.data_timestamp = None

if st.session_state.data_timestamp:
    st.sidebar.markdown(f"**Data timestamp:** {st.session_state.data_timestamp}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("follow_ups"):
            st.markdown("**Follow-ups:**")
            for item in msg["follow_ups"]:
                st.markdown(f"- {item}")

user_input = st.chat_input("Ask about a commodity price, trend, procurement, or news")
if user_input:
    logger.info("ui.message session_id=%s message_len=%s", st.session_state.session_id, len(user_input))
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    payload = {"session_id": st.session_state.session_id, "message": user_input}
    logger.info("ui.request.start session_id=%s", st.session_state.session_id)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(f"{API_URL}/chat", json=payload, timeout=3600)
                response.raise_for_status()
                data = response.json()
                answer = data.get("answer_text", "")
                follow_ups = data.get("follow_ups", [])
                st.session_state.data_timestamp = data.get("data_timestamp")
                logger.info("ui.request.done session_id=%s", st.session_state.session_id)
            except requests.exceptions.RequestException as exc:
                logger.exception("ui.request.error session_id=%s", st.session_state.session_id)
                answer = f"Request failed: {exc}"
                follow_ups = [
                    "Is the FastAPI server running on port 8000?",
                    "Is the Azure OpenAI key/endpoint configured?",
                ]

        st.markdown(answer)
        if follow_ups:
            st.markdown("**Follow-ups:**")
            for item in follow_ups:
                st.markdown(f"- {item}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "follow_ups": follow_ups}
    )

