from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Sentiment of the review")

struct_model = model.with_structured_output(SentimentSchema)

class DiagnosisOutput(BaseModel):
    issue_type: Literal["Performance", "Bug", "Support", "Other"] = Field(description= 'The category of issue mentioned in the review')
    tone: Literal["angry", "disappointed", "frustrated" , "calm"] = Field('The emotional tone expressed by theuser')
    urgency: Literal ["low", "medium", "high" ] = Field(description='How urgent or critical the issue appears to be')

diagnosis_model = model.with_structured_output(DiagnosisOutput)

class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str

graph = StateGraph(ReviewState)

def find_sentiment(state: ReviewState):
    prompt = f"Find the sentiment of the review - {state['review']}"
    sentiment = struct_model.invoke(prompt)

    return {'sentiment': sentiment.sentiment}

def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    if state['sentiment'] == 'positive':
       return "positive_response"
    else:
       return "run_diagnosis"
    
def positive_response(state: ReviewState):
    prompt = f"Write a warm thank you note in response to this review - {state['review']}."
    response = model.invoke(prompt).content

    return {'response': response}

def run_diagnosis(state: ReviewState):
    prompt = f"""Diagnose this negative review {state['review']}. Return issue type, tone and urgency"""
    diagnosis = diagnosis_model.invoke(prompt)

    return {'diagnosis': diagnosis.model_dump()}

def negative_response(state: ReviewState):
    diagnosis = state['diagnosis']
    prompt = f"""You are a support assistant. The user has a {diagnosis['issue_type']} issue, sounded {diagnosis['tone']}, and marked urgency of {diagnosis['urgency']} level. Write a empathetic helpful resolution message."""
    response = model.invoke(prompt)

    return {'response': response}

graph.add_node('find_sentiment', find_sentiment)
graph.add_node('positive_response', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_response', negative_response)

graph.add_edge(START, 'find_sentiment')
graph.add_conditional_edges('find_sentiment', check_sentiment,
    {
        "positive_response": "positive_response",
        "run_diagnosis": "run_diagnosis"
    }
)
graph.add_edge('positive_response', END)

graph.add_edge('run_diagnosis','negative_response')
graph.add_edge('negative_response', END)

workflow = graph.compile()

initial_state1 = {
    'review': 'I have been using this app fqr about a month now, and I must say, the user interface is incredibly and intuitive. Everything is exactly where youd expect it to be. Its rare to find something that just works without needing a tutorial Great job to the design team!'
}

initial_state2 = {
    'review': 'Worst phone used ever'
}
output_state = workflow.invoke(initial_state2)

print(output_state)