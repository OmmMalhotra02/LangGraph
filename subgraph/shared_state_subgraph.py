# Common state of subgraph and parent graph

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph
from typing import TypedDict

load_dotenv()

# *** Shared State ****
class ParentState(TypedDict):
    question: str
    eng_answer: str
    hn_answer: str

# ****Sub graph ******
sub_llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

def subGraph_Translate(state: ParentState):
    prompt = f"""Translate the give text from english to hindi exactly as it is, text - {state['eng_answer']}"""
    result = sub_llm.invoke(prompt).content

    return {'hn_answer': result}

subgraph_builder = StateGraph(ParentState)

subgraph_builder.add_node('translate_text', subGraph_Translate)

subgraph_builder.add_edge(START, 'translate_text')
subgraph_builder.add_edge('translate_text', END)

subgraph = subgraph_builder.compile()

# ***** Parent Graph ******

def gen_ans(state: ParentState):
    prompt = f"""Answer the following question in short, question - {state['question']}"""
    result = parent_llm.invoke(prompt).content

    return {'eng_answer': result}

parent_llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

parentgraph_builder = StateGraph(ParentState)

parentgraph_builder.add_node('gen_ans', gen_ans)
parentgraph_builder.add_node('translate', subgraph)

parentgraph_builder.add_edge(START, 'gen_ans')
parentgraph_builder.add_edge('gen_ans', 'translate')
parentgraph_builder.add_edge('translate', END)

translator_workflow = parentgraph_builder.compile()

translated_resp = translator_workflow.invoke({'question': 'What is mettalurgy?'})

print(translated_resp)