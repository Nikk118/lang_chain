from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel

load_dotenv()

llm1=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
)

llm2=HuggingFaceEndpoint(
     repo_id="meta-llama/Llama-3.1-8B-Instruct",
)

model1=ChatHuggingFace(llm=llm1)

model2=ChatHuggingFace(llm=llm2)

parser=StrOutputParser()

templete1=PromptTemplate(template="give me a detail explanation about the following topic \n{text}",
                         input_variables=['text'])

templete2=PromptTemplate(template="generate 5 short question from the following text \n {text}",
                         input_variables=['text'])
templete3=PromptTemplate(template="merrge the provided notes and quiz into a single document \n notes-> {notes} and quiz-> {quiz}",
                         input_variables=['notes','quiz'])

parallel_chain=RunnableParallel({
    'notes':templete1|model1|parser,
    'quiz':templete2|model2|parser
})

merge_chain=templete3|model1|parser

chain =parallel_chain|merge_chain

text="""LangChain is a powerful framework designed to simplify the development of applications powered by large language models (LLMs). It provides modular components for handling prompts, managing memory, connecting to external data sources, and chaining multiple steps into a single workflow. Developers can use LangChain to build chatbots, question-answering systems, document analyzers, and AI agents that interact with APIs or databases. It supports integration with various LLM providers like OpenAI and Hugging Face, making it flexible and adaptable. By organizing complex AI logic into reusable pieces, LangChain helps developers move faster and build more reliable, scalable AI applications."""

# result=chain.invoke({"text":text})

chain.get_graph().print_ascii()

# print(result)