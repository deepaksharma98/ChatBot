import streamlit as st
from Chat import get_answer_from_backend_1
import time

def typewriter_effect(text, delay=0.01):
    """Simulate typing animation for chatbot responses."""
    placeholder = st.empty()
    displayed_text = ""
    for char in text:
        displayed_text += char
        placeholder.markdown(displayed_text)
        time.sleep(delay)

st.title("💬 Benefit Bot")


# Select country option
country = st.selectbox('🌍 Select your country:', ['United States', 'France'])

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "feedback_store" not in st.session_state:
    st.session_state.feedback_store = []   # store feedback locally in session

# Display chat messages from history
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # If it's an assistant message, add feedback buttons
        if message["role"] == "assistant":
            cols = st.columns([1,1,6])
            with cols[0]:
                if st.button("👍", key=f"up_{i}"):
                    st.session_state.feedback_store.append({"response": message["content"], "feedback": "👍"})
                    st.success("Thanks for your feedback! 👍")
            with cols[1]:
                if st.button("👎", key=f"down_{i}"):
                    st.session_state.feedback_store.append({"response": message["content"], "feedback": "👎"})
                    st.warning("Feedback noted 👎")

# User input
if prompt := st.chat_input("Type your question..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant response
    response = get_answer_from_backend_1(prompt, country)

    with st.chat_message("assistant"):
        typewriter_effect(response)

    # Save assistant response in history
    st.session_state.messages.append({"role": "assistant", "content": response})
