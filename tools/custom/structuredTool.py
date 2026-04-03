from langchain_community.tools import StructuredTool
from pydantic import BaseModel,Field

class muliplyInput(BaseModel):
    a: int =Field(description="first number")
    b: int =Field(description="second number")

def multiply_fun(a:int,b:int)->int:
    return a*b

muliplyTool=StructuredTool.from_function(
    func=multiply_fun,
    name="multiply",
    description="muliplication of numbers",
    args_schema=muliplyInput
)

result=muliplyTool.invoke({'a':2,'b':4})
print(result)

print(muliplyTool.name)
print(muliplyTool.description)

