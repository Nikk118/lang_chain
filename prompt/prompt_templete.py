from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import streamlit as st 
from langchain_core.prompts import load_prompt

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct"
)

model=ChatHuggingFace(llm=llm)

st.header("research tool")

paper_name=st.selectbox("select  a research paper name",["attention all you need","word to vec paper","gpt paper"])
style_input=st.selectbox("select explanation type",["beginner-friendly","intermediate","advanced"])

length_input=st.selectbox("select paper length",["short","medium","long"])

template=load_prompt(path="templete.json")



if st.button("summarize"):

    chain=template|model

    result=prompt=chain.invoke({'paper_name':paper_name,'style_input':style_input,'length_input':length_input})
    st.write(result.content)

    # prompt=template.invoke({'paper_name':paper_name,'style_input':style_input,'length_input':length_input})

    # result=model.invoke(prompt)
    # st.write(result.content)