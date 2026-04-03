from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.runnables import RunnablePassthrough,RunnableParallel,RunnableSequence
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# RunnablePassthrough,RunnableParallel,RunnableSequence

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
)

parser=StrOutputParser()

prompt1=PromptTemplate(template="give me a joke")

model=ChatHuggingFace(llm=llm)

prompt2=PromptTemplate(template="exaplain the following joke {joke}",
                       input_variables=['joke'])

joke_gen_chain=prompt1|model|parser

parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'explanation':RunnableSequence(prompt2|model|parser)
})

chain=RunnableSequence(joke_gen_chain|parallel_chain)

result=chain.invoke({})

print(result['explanation'])





