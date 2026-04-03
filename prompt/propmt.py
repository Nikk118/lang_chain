from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
import streamlit as st
load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
)
model=ChatHuggingFace(llm=llm)
st.header('research tool')
user_input=st.text_input("enter your question")

if st.button("summarize"):
    result=model.invoke(user_input)
    st.write(result.content)
