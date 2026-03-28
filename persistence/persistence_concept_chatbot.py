from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
from typing import Annotated
from langgraph.graph.message import BaseMessage, add_messages
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

checkptr = MemorySaver()

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    response = model.invoke(state['messages'])
    return {'messages': [response]}

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkptr)

# intial_state = {'messages': [HumanMessage(content='What is weather today in Pune')]}

# output_state = chatbot.invoke(intial_state)
# print(output_state)


while True:
    user_message = input('Type here: ')
    if user_message.strip().lower() in ['exit', 'bye', 'end']:
        break
    config = {'configurable': {'thread_id': 1}}
    resposne = chatbot.invoke({'messages': [HumanMessage(content={user_message})]}, config=config)
    print('AI: ', resposne['messages'][-1].content)

chatbot_state = chatbot.get_state(config=config)
print(chatbot_state)
