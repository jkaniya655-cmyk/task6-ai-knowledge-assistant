import streamlit as st
from google.genai import types

from common import MODEL, get_client

SYSTEM_PROMPT = """You are an assistant for interns.
Rules:
1. Answer in simple English.
2. Start with a direct answer, then give up to 5 bullet points.
3. If you do not know something, say so. Never invent dates, links or policies."""


def render():
    st.subheader("💬 AI Chat")
    st.caption("Ask general questions. The assistant remembers this conversation.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for message in st.session_state.chat_messages:
        st.chat_message(message["role"]).write(message["text"])

    question = st.chat_input("Ask a question", key="chat_input")
    if not question:
        return

    st.chat_message("user").write(question)
    history = st.session_state.chat_messages + [{"role": "user", "text": question}]
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["text"])],
        )
        for m in history
    ]

    try:
        with st.spinner("Thinking..."):
            response = get_client().models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            )
        answer = response.text or "No answer was returned. Try rephrasing."
        st.chat_message("assistant").write(answer)
        st.session_state.chat_messages = history + [
            {"role": "assistant", "text": answer}
        ]
    except Exception as error:
        st.error(f"Request failed: {error}")