import streamlit as st

import common  # noqa: F401  (adds the project root to the path)
from api.assistant import ask

st.title("Ask the assistant")
st.caption("Historical demo on M5 data. Stock levels are assumed.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["text"])

question = st.chat_input("Example: Which products in CA_1 are high risk?")

if question:
    st.chat_message("user").write(question)

    with st.spinner("Checking the data..."):
        try:
            answer = ask(question)
        except Exception as error:
            print(error)  # full details stay in the terminal
            answer = "Sorry, the assistant is not available right now. Try again."

    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "user", "text": question})
    st.session_state.messages.append({"role": "assistant", "text": answer})
