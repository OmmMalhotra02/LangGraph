# separate states of subgraph and parent graph

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph
from typing import TypedDict

load_dotenv()

# ****** sub graph ******
sub_llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

class SubGraphState(TypedDict):
    input_text: str
    translation: str

def subGraph_Translate(state: SubGraphState):
    prompt = f"""Translate the give text from english to hindi exactly as it is, text - {state['input_text']}"""
    result = sub_llm.invoke(prompt).content

    return {'translation': result}

subgraph_builder = StateGraph(SubGraphState)
subgraph_builder.add_node('subGraph_Translate', subGraph_Translate)

subgraph_builder.add_edge(START, 'subGraph_Translate')
subgraph_builder.add_edge('subGraph_Translate', END)

subgraph = subgraph_builder.compile()

# ******* Parent Graph *******

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite')

class ParentState(TypedDict):
    question: str
    eng_answer: str
    hn_answer: str

def gen_ans(state: ParentState):
    prompt = f"""Answer the following question in short, question - {state['question']}"""
    result = llm.invoke(prompt).content

    return {'eng_answer': result}

def translate_answer(state: ParentState):
    resp = subgraph.invoke({'input_text': state['eng_answer']})
    return {'hn_answer': resp['translation']}

parentgraph_builder = StateGraph(ParentState)

parentgraph_builder.add_node('gen_ans', gen_ans)
parentgraph_builder.add_node('translate_answer', translate_answer)

parentgraph_builder.add_edge(START, 'gen_ans')
parentgraph_builder.add_edge('gen_ans', 'translate_answer')
parentgraph_builder.add_edge('translate_answer', END)

translator_workflow = parentgraph_builder.compile()

translated_resp = translator_workflow.invoke({'question': 'What is mettalurgy?'})

print(translated_resp)