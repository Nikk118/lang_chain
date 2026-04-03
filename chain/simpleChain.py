from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
)

model=ChatHuggingFace(llm=llm)

parser=StrOutputParser()

templete=PromptTemplate(template="give me 5 fact about langchain "
)
chain=templete|model|parser

# result=chain.invoke({})

chain.get_graph().print_ascii()
