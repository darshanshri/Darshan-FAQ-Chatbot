import streamlit as st
import requests

st.title("🤖 FAQ-Chatbot")
question = st.text_input("Ask your question:")

if st.button("Submit") and question:
    response = requests.post("http://127.0.0.1:8000/query", json={"question": question})
    if response.status_code == 200:
        data = response.json()
        st.subheader("English Answer")
        st.write(data.get("english_answer", "N/A"))
        st.subheader("Jawapan (Malay)")
        st.write(data.get("malay_answer", "N/A"))
    else:
        st.error("Error: " + response.text)
