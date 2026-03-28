from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
from typing import Annotated
from langchain_core.messages import HumanMessage
from langgraph.graph.message import BaseMessage, add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()
import sqlite3

conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkPointer = SqliteSaver(conn=conn)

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

resp = chatbot.invoke({
    'messages': [HumanMessage(content='Hi')],
}, config={'configurable': {'thread_id': "thread-2"}})

print(resp)

def return_all_threads():
    all_threads = set()
    for checkpoint in checkPointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)
