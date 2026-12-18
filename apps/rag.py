from utils.rag_helper import build_rag_chain
import streamlit as st



def run_streamlit_App():
    st.title("RAG Knowledge Assistant")
    user_input = st.text_input("What is your question? :")
    response = build_rag_chain().invoke({"input": user_input})
    st.write(f"Here's info you requested\n: {response}")

if __name__ == "__main__":
    run_streamlit_App()