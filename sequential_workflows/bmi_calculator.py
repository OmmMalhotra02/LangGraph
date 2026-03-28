from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class BMIState(TypedDict):
    w_kg: float
    h_m: float
    bmi: float
    category: str

graph = StateGraph(BMIState)

def calculate_bmi(state: BMIState) -> BMIState:
    weight = state['w_kg']
    height = state['h_m']
    bmi = weight/(height**2)

    state['bmi'] = round(bmi, 2)
    return state

def label_bmi(state: BMIState) -> BMIState:
    bmi = state['bmi']
    if bmi < 18.5:
        state[ "category"] = "Underweight"
    elif bmi < 25:
        state [ "category" ] = "Normal "
    elif 25 <= bmi < 30:
        state [ "category" ] = "Overweight"
    else:
        state [ "category" ] = "Obese"
    return state

graph.add_node('calculate_bmi', calculate_bmi)
graph.add_node('label_bmi', label_bmi)

graph.add_edge(START, 'calculate_bmi')
graph.add_edge('calculate_bmi', 'label_bmi')
graph.add_edge('calculate_bmi', END)

workflow = graph.compile()
output_state = workflow.invoke({'w_kg': 80, 'h_m': 1.73})
print(output_state['bmi'], " ", output_state['category'])

png_bytes = workflow.get_graph().draw_mermaid_png()
with open('worflow_graph.png', 'wb') as f:
    f.write(png_bytes)
print("Graph saved as workflow_graph.png")