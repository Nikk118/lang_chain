from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage
from langchain_classic.tools import tool
import requests
load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",  
    api_key=os.getenv("GROQ_API_KEY")
)


@tool
def get_currancy_conversion_rate(amount:float,base_currancy: str, target_currancy: str) -> float:
    """Returns the final converted amount using conversion rate between two currencies."""
    url = f"https://v6.exchangerate-api.com/v6/{os.getenv('EXCHANGE_RATE_API')}/pair/{base_currancy}/{target_currancy}"
    response = requests.get(url).json()
    conversion_rate=response["conversion_rate"]
    return amount*conversion_rate


llm_with_tools=llm.bind_tools([get_currancy_conversion_rate])

userinput=input("enter from which currancy to convert which currancy")

message=[HumanMessage(userinput)]
result=llm_with_tools.invoke(message)
tool_call=result.tool_calls[0]
tool_result=get_currancy_conversion_rate.invoke(tool_call["args"])
message.append(result)

message.append(
    ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"]
    )
)

final=llm_with_tools.invoke(message)
print(final.content)
