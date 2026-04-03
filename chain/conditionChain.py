from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import Literal
from langchain_core.runnables import RunnableBranch,RunnableLambda

load_dotenv()

llm=HuggingFaceEndpoint(
     repo_id="meta-llama/Llama-3.1-70B-Instruct",
)

model=ChatHuggingFace(llm=llm)

parser=StrOutputParser()

class Feedback(BaseModel):
    sentiment:Literal['positive','negative']=Field(description="sentiment of the feedback")

parser2=PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="""
You are a strict JSON generator.

Return ONLY a JSON object with this schema:
{format_instructions}

Do NOT return:
- function calls
- tool usage
- explanations
- code


The output must be a simple JSON object like:
{{"sentiment": "positive"}}
Feedback:
{feedback}
""",
    input_variables=['feedback'],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)
classifer_chain=prompt1|model|parser2

prompt2=PromptTemplate(template="write an appropirate message or this poistive feedback \n {feedback}",
                       input_variables=['feedback'])

prompt3=PromptTemplate(template="write an appropirate message or this negative feedback \n {feedback}",
                       input_variables=['feedback'])

branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive',prompt2|model|parser),
    (lambda x:x.sentiment=='negative',prompt3|model|parser),
    RunnableLambda(lambda x:"could not find sentiment")
)

chain=classifer_chain|branch_chain

result=chain.invoke({"feedback":"this phone is beautfull"})
print(result)
chain.get_graph().print_ascii()

