from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

chat_templete=ChatPromptTemplate([
    ('system','you are a helpfull customer support agent'),
    MessagesPlaceholder(variable_name="chat_history"),
    ('human','{query}')
]
)
chat_history=[]
with open('chat_history.txt') as f:
    chat_history.extend(f.readlines())


prompt=chat_templete.invoke({'chat_history':chat_history,'query':'explain again'})

print(prompt)