from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.6
)

model=ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name:str=Field(description="name of the person")
    age:int=Field(description="age of the person")
    city:str=Field(description="city of the person")

parser=PydanticOutputParser(pydantic_object=Person)

templete=PromptTemplate(template="""
Generate name, age, and city of a fictional {place} person.

{format_instructions}

IMPORTANT:
- Return ONLY valid JSON
- Do not include explanation
- Do not include code
""",
                        input_variables=['place'],
                        partial_variables={"format_instructions":parser.get_format_instructions()})

chain=templete|model|parser

result=chain.invoke({"place":"india"})

print(result)