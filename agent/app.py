from langchain_community.tools import DuckDuckGoSearchRun
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor,create_react_agent
from langchain_classic import hub
from langchain.messages import HumanMessage


load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.6
)

llm=ChatHuggingFace(llm=llm)

searchTool=DuckDuckGoSearchRun()


tools=[searchTool]

prompt=hub.pull("hwchase17/react")

agent=create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

agent_executer=AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

user_input=input("ask a question: ")



result=agent_executer.invoke({"input":user_input})

print(result['output'])



