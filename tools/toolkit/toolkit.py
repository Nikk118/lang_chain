from langchain_community.tools import tool

@tool
def muliply(a:int,b:int)->int:
    """multliply two numbers"""
    return a*b

@tool
def sum(a:int,b:int)->int:
    """sum of two numbers"""
    return a+b


class mathToolKit:
    def get_tools(self):
        return [muliply,sum]
    

toolkit=mathToolKit()
tools=toolkit.get_tools()

for tool in tools:
    print(tool.invoke({'a':2,'b':4}))