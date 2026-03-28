from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class QA(TypedDict):
    question: str
    answer: str

def llmQA(state: QA) -> QA:
    q = state['question']
    response = model.invoke(f'Answet the given question \n {q}')
    state['answer'] = response.content
    return state

graph = StateGraph(QA)

graph.add_node('llmQA', llmQA)

graph.add_edge(START, 'llmQA')
graph.add_edge('llmQA', END)

workflow = graph.compile()
output_state = workflow.invoke({'question': 'What is current vegetation cover in India'})

print(output_state)