# abstract calss for all tool 

from langchain_community.tools import BaseTool
from pydantic import BaseModel,Field
from typing import Type


class multiplyInput(BaseModel):
    a:int =Field(description="first number")
    b:int=Field(description="second number")

class multiplyTool(BaseTool):
    name:str="multiply",
    description:str="muliplication of numbers",
    args_schema:Type[BaseModel]=multiplyInput

    def _run(self,a:int ,b:int):
        return a*b
    
muliply_Tool=multiplyTool()

result=muliply_Tool.invoke({'a':2,'b':4})
print(result)
print(muliply_Tool.name)
print(muliply_Tool.description)
print(muliply_Tool.args_schema)
    