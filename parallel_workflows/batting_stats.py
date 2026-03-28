from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class Stats(TypedDict):
    runs: int
    balls: int
    fours: int  
    sixes: int

    strike_rate: float
    balls_per_boundary: float
    boundary_percentage: float

    summary: str

def calculate_sr(state: Stats):
    strike_rate = (state['runs']/state['balls'])*100
    
    return {'strike_rate': strike_rate}

def calculate_bpb(state: Stats):
    balls_per_boundary = state['balls']/(state['fours']+state['sixes'])

    return {'balls_per_boundary': balls_per_boundary}

def calculate_bp(state: Stats) -> Stats:
    boundary_percentage = ((state['fours']*4 + state['sixes']*6)/state['runs'])*100

    return {'boundary_percentage': boundary_percentage}

def summary(state: Stats):
    summary = f'''
    Strike Rate - {state['strike_rate']}
    Balls per boundary - {state["balls_per_boundary"]}
    Boundary percent - {state['boundary_percentage']}
    '''

    return {'summary': summary}
    

graph = StateGraph(Stats)
graph.add_node('calculate_sr', calculate_sr)
graph.add_node('calculate_bpb', calculate_bpb)
graph.add_node('calculate_bp', calculate_bp)
graph.add_node('summary', summary)

graph.add_edge(START, 'calculate_sr')
graph.add_edge(START, 'calculate_bpb')
graph.add_edge(START, 'calculate_bp')

graph.add_edge('calculate_sr', 'summary')
graph.add_edge('calculate_bpb', 'summary')
graph.add_edge('calculate_bp', 'summary')

graph.add_edge('summary', END)

workflow = graph.compile()

output_result = workflow.invoke({
    'runs': 100,
    'balls': 33,
    'fours': 6,
    'sixes': 4
})

print(output_result['summary'])