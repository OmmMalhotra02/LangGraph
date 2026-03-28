from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, Annotated
from langgraph.graph.message import BaseMessage, add_messages
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()

checkPointer = InMemorySaver()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class ChatSchema(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatSchema):
    response = model.invoke(state['messages'])
    return {'messages': [response]}

graph = StateGraph(ChatSchema)

graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkPointer)

# while(True):
#     user_input = input("Type here: ")
#     if user_input.lower().strip() in ['exit', 'stop', 'bye']:
#         break
#     config = {'configurable': {'thread_id': 1}}
#     response = chatbot.invoke({'messages': [HumanMessage(content={user_input})]}, config=config)
#     print('AI: ', response['messages'][-1].content)