from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(
   repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.6
)

model=ChatHuggingFace(llm=llm)

parser=JsonOutputParser()

templete=PromptTemplate(template="give me name and age of a fictional character \n{formate_instructions}",
                        input_variables=[],
                        partial_variables={"formate_instructions":parser.get_format_instructions}
                        )
# prompt=templete.format()
# result=model.invoke(prompt)
# print(parser.parse(result.content))
chain=templete|model|parser

result=chain.invoke({})

print(result)






