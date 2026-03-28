from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class Blog(TypedDict):
    topic: str
    outline: str
    content: str

def create_outline(state: Blog) -> Blog:
    topic = state['topic']
    prompt = f'Generate a structured outline for a blog on topic - {topic}'
    outline = model.invoke(prompt).content
    state['outline'] = outline

    return state

def generate_content(state: Blog) -> Blog:
    topic = state['topic']
    outline = state['outline']
    prompt = f'Write a 50 line blog to be posted on LinkedIn on title - {topic} following the given outline - {outline}'
    content = model.invoke(prompt).content
    state['content'] = content

    return state

graph = StateGraph(Blog)

graph.add_node('create_outline', create_outline)
graph.add_node('generate_content', generate_content)

graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'generate_content')
graph.add_edge('generate_content', END)

workflow = graph.compile()

output_state = workflow.invoke({'topic': 'Future of Cloud Engineers in world of AI'})
print(output_state['content'])