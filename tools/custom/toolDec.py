from langchain_community.tools import tool

# using tool decorator
@tool
def muliply(a:int,b:int)->int:
    """multliply two numbers"""
    return a*b

result=muliply.invoke({'a':2,'b':4})
print(result)
print(muliply.description)
print(muliply.name)
print(muliply.args)




