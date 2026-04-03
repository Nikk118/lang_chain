from langchain_core.prompts import ChatPromptTemplate
from langchain.messages import SystemMessage,HumanMessage




# dynamic templete
chat_templete=ChatPromptTemplate([

    ('system','you are a helpfull {domain} expert'),
    ('human','explain in simple terms,what is {topic}'),
    # SystemMessage(content="you are a helpful {domain} expert"),
    # HumanMessage(content="explain in simple terms,what is {topic}")
])

prompt=chat_templete.invoke({"domain":"computer science","topic":"attention all you need"})

print(prompt)