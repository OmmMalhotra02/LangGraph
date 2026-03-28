from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages, BaseMessage
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain.messages import AIMessage

from langgraph.types import interrupt, Command

load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

checkpointer = MemorySaver()

class MessageState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_hitl(state: MessageState):
    decision = interrupt({
        "type": "approval",
        "reason": "Model is about to answer a question",
        "question": state['messages'][-1].content,
        "instruction": "Approve this quesiton? yes/no"
    })

    if decision['approved'] == "no":
        return {"messages": [AIMessage(content="Not approved")]}
    
    else:
        response = llm.invoke(state['messages'])
        return {"messages": response}

graph = StateGraph(MessageState)

graph.add_node('chat_hitl', chat_hitl)

graph.add_edge(START, 'chat_hitl')
graph.add_edge('chat_hitl', END)

workflow = graph.compile(checkpointer=checkpointer)

config = {'configurable': {"thread_id": '1'}}

input_data = {
    "messages": (
        "user", "Explain gradient descent"
    )
}

resp = workflow.invoke(input_data, config=config)

user_input = input(f"Backend request {resp['__interrupt__'][0].value}, Approve yes/no: ")

final_result = workflow.invoke(
    Command(resume={"approved": user_input}),
    config=config
)

print(final_result)