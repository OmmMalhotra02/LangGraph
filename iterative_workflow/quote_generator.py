from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class State(TypedDict):
    
    topic: str
    qoute: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int

class Evaluation_Schema(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(description="Final evaluation on analysing quote content.")
    feedback: str = Field(..., description="Constructive feedback on the quote generated.")
    score: int = Field(..., ge=0, lt=6, description="Total score from rubric (0-5).")

evaluator_model = model.with_structured_output(Evaluation_Schema)

graph = StateGraph(State)

def generate_qoute(state: State):
    prompt = f"You are an expert video content and motivational quote write. Generate a qoute on topic - {state['topic']}"
    response = model.invoke(prompt).content

    return {'qoute': response}

def evaluate(state: State):
    prompt=f"You are social media quote critic and a highly demotivated person. Evaluate the quote - {state['qoute']} on the basis a benchmark criteria you decide to be best."
    response = evaluator_model.invoke(prompt)

    return{'evaluation': response.evaluation, 'feedback': response.feedback}

def optimize(state: State):
    prompt=f"Improve the quote on topic - {state['topic']} with original quote content - {state['qoute']} on the basis of the feedback received - {state['feedback']}"
    resp = model.invoke(prompt).content
    iteration = state['iteration']+1

    return {'tweet': resp, 'iteration': iteration}

def route_evaluation(state: State):
    if state['evaluation'] == 'approved' or state['iteration'] >=state['max_iteration']:
        return 'approved'
    else:
        return 'needs_improvement'


graph.add_node('generate', generate_qoute)
graph.add_node('evaluate', evaluate)
graph.add_node('optimize', optimize)

graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')
graph.add_conditional_edges('evaluate', route_evaluation, {
    'approved': END,
    'needs_improvement': 'optimize'
})

graph.add_edge('optimize', 'evaluate')

workflow = graph.compile()
# png_bytes = workflow.get_graph().draw_mermaid_png()
# with open('worflow_graph.png', 'wb') as f:
#     f.write(png_bytes)
# print("Graph saved as workflow_graph.png")

initial_state={
    'topic': 'Nature & Wildlife',
    'iteration': 1,
    'max_iteration': 5
}

output_state = workflow.invoke(initial_state)
print(output_state)