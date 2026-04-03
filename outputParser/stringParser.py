from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.6
)

model=ChatHuggingFace(llm=llm)

templete=PromptTemplate(template="give a detail information about {topic}",
                        input_variables=['topic'])

templete2=PromptTemplate(template="summarize this in a single line \n{result}",
                         input_variables=['result'])



parser=StrOutputParser()

chain=templete| model  | parser | templete2 | model | parser

result=chain.invoke({"topic":"blackhole"})

print(result)