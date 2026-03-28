from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import operator
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class EvaluationSchema(BaseModel):
    feedback: str = Field(description='Detailed feedback of the essay')
    score: int = Field(description='Score out of 10', ge=0, le=10)

struct_model = model.with_structured_output(EvaluationSchema)

essay = """The youth play a crucial role in the growth and development of India in 2026. With their energy, creativity, and innovative ideas, young people help drive progress in many fields. They contribute to the economy by becoming entrepreneurs, professionals, and skilled workers. Youth are also actively involved in technology, helping India grow in areas such as digital services, startups, and innovation. Through education and skill development, they prepare themselves to face future challenges and opportunities. Young citizens also bring social change by raising awareness about important issues and promoting unity and equality in society. They participate in civic activities and elections, which strengthens democracy. In addition, many young people support sustainable development and work towards protecting the environment. Therefore, the youth of India are a powerful force in building a strong, modern, and prosperous nation."""

class EvaluationState(TypedDict):
    essay: str
    language_feedback: str
    depth_feedback: str
    clarity_feedback: str
    individual_score: Annotated[list[int], operator.add]

    overall_feedback: str
    avg_score: float

graph = StateGraph(EvaluationState)

def evaluate_language(state: EvaluationState):
    prompt = f"Evaluate the language quality of the following essay and provide a feedback and assign a score out of 10 \n {state['essay']}"
    output = struct_model.invoke(prompt)

    return {'language_feedback': output.feedback, 'individual_score': [output.score]}

def evaluate_analysis(state: EvaluationState):
    prompt = f"Evaluate the depth of analysis of the following essay and provide a feedback and assign a score out of 10 \n {state['essay']}"
    output = struct_model.invoke(prompt)

    return {'depth_feedback': output.feedback, 'individual_score': [output.score]}

def evaluate_thought(state: EvaluationState):
    prompt = f"Evaluate the clarity of thought of the following essay and provide a feedback and assign a score out of 10 \n {state['essay']}"
    output = struct_model.invoke(prompt)

    return {'clarity_feedback': output.feedback, 'individual_score': [output.score]}

def final_evaluation(state: EvaluationState):
    prompt = f"""Based on the following feedbacks, create a summarized feedback \n language feedback - {state['language_feedback']} \n depth of analysis - {state['depth_feedback']} \n clarity of thoughts - {state['clarity_feedback']}"""
    overall_feedback = model.invoke(prompt)
    
    avg_score = sum(state['individual_score'])/len(state['individual_score'])

    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}


graph.add_node('evaluate_language', evaluate_language)
graph.add_node('evaluate_analysis', evaluate_analysis)
graph.add_node('evaluate_thought', evaluate_thought)
graph.add_node('final_evaluation', final_evaluation)

graph.add_edge(START, 'evaluate_language')
graph.add_edge(START, 'evaluate_analysis')
graph.add_edge(START, 'evaluate_thought')

graph.add_edge('evaluate_language', 'final_evaluation')
graph.add_edge('evaluate_analysis', 'final_evaluation')
graph.add_edge('evaluate_thought', 'final_evaluation')

graph.add_edge('final_evaluation', END)

workflow = graph.compile()

initial_state = {
    'essay': essay
}
output = workflow.invoke(initial_state)

print(output)