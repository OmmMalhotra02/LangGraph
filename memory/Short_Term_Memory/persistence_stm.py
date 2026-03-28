from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

def get_answer(state: MessagesState):
    resp = llm.invoke(state['messages'])
    return {'messages': [resp]}

graph = StateGraph(MessagesState)

graph.add_node('get_answer', get_answer)
graph.add_edge(START, 'get_answer')
graph.add_edge('get_answer', END)

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"

# with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
#     checkpointer.setup()

#     workflow = graph.compile(checkpointer=checkpointer)
#     config = {'configurable': {'thread_id': 1}}
#     result1 = workflow.invoke({'messages': "Hi my name is Omm"}, config)
#     print(result1)

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()

    workflow = graph.compile(checkpointer=checkpointer)
    config = {'configurable': {'thread_id': 1}}

    result2 = workflow.invoke({'messages': "What is my name"}, config)
    print(result2)