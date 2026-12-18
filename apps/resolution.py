import streamlit as st
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing_extensions import Literal
from openai import OpenAI
import os
from typing import Annotated
from langgraph.graph.message import add_messages
import matplotlib.pyplot as plt
from utils.rag_helper import build_rag_chain

endpoint = "https://timothynguyen2000-6648-resource.services.ai.azure.com/openai/v1"
deployment_name = "gpt-5-mini-1"
api_key = os.getenv("AZURE_API_KEY")

class SeverityClassification(BaseModel):
    severity: Literal["Critical", "High", "Medium", "Low"] = Field(
        description="Determine the severity of the customer complaint to business reputation"
    )

class EscalateClassification(BaseModel):
    escalate: Literal["Yes", "No"] = Field(
        description="Determine whether the customer complaint should be escalated based on resolution guidelines"
    )

class State(TypedDict):
    user_input: str
    severity: str
    knowledge: str
    escalate: str
    response: str
    plan: str
    error: str

#Create OpenAI client
client = OpenAI(
    base_url=endpoint,
    api_key=api_key
)

def analyzer_agent(state: State):
    try:
        response = client.chat.completions.parse(
        model=deployment_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Determine in one word the severity"
                            "of the customer complaint to business reputation - critical, high, medium, low"
            },
            {
                "role": "user",
                "content": state["user_input"]
            }
        ],
        response_format=SeverityClassification,
        )
        parsed_message =  response.choices[0].message.parsed
    except Exception as e:
        return {"error": f"Error occured while trying to determine severity: {str(e)}"}
    return {
        "severity": parsed_message.severity
    }

def investigator_agent(state: State):
    response = client.chat.completions.create(
    model=deployment_name,
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant. Given a customer complaint, rephrase that complaint to have semantic meaning."
        },
        {
            "role": "user",
            "content": state["user_input"]
        }
    ]
    )
    rephrased_query =  response.choices[0].message.content
    knowledge = build_rag_chain().invoke({"input": rephrased_query})
    return {"knowledge": knowledge}

def planner_agent(state: State):
    try:
        response = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant."
                            "Take into account whether the customer complaint will be escalated and the resolution guidelines."
                            f"Will it be escalated?: {state.get("escalate")}\n"
                            f"Resolution Guidelines: {state.get("knowledge")}\n"
                            "Create an outline of resolution steps you can give to a customer service representative to address the complaint.\n"
            },
            {
                "role": "user",
                "content": state["user_input"]
            }
        ]
        )
        parsed_message =  response.choices[0].message.content
    except Exception as e:
        return {"error": f"Error occured while trying determine whether to escalate: {str(e)}"}
    return {
            "plan": parsed_message
    }

def communicator_agent(state: State):
    try:
        response = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant."
                            "Take into account the plan to address the customer complaint.\n"
                            f"Plan: {state.get("plan")}\n"
                            "Draft a response to send back to the customer.\n"
            },
            {
                "role": "user",
                "content": state["user_input"]
            }
        ]
        )
        parsed_message =  response.choices[0].message.content
    except Exception as e:
        return {"error": f"Error occured while trying to draft response: {str(e)}"}
    return {
            "response": parsed_message
    }

def escalation_agent(state: State):
    try:
        response = client.chat.completions.parse(
        model=deployment_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Determine whether the customer complaint should be escalated based on the resolution guidelines."
                            f"Resolution Guidelines:\n {state.get("knowledge")}"
            },
            {
                "role": "user",
                "content": state["user_input"]
            }
        ],
        response_format=EscalateClassification,
        )
        parsed_message =  response.choices[0].message.parsed
    except Exception as e:
        return {"error": f"Error occured while trying determine whether to escalate: {str(e)}"}
    return {
            "escalate": parsed_message.escalate
    }

def build_workflow():
    # Create LangGraph Workflow
    workflow = StateGraph(State)
    workflow.add_node("analyzer_agent", analyzer_agent)
    workflow.add_node("investigator_agent", investigator_agent)
    workflow.add_node("planner_agent", planner_agent)
    workflow.add_node("communicator_agent", communicator_agent)
    workflow.add_node("escalation_agent", escalation_agent)
    workflow.add_edge(START, "analyzer_agent")    
    workflow.add_edge("analyzer_agent", "investigator_agent")    
    workflow.add_edge("investigator_agent", "escalation_agent")    
    workflow.add_edge("escalation_agent", "planner_agent")    
    workflow.add_edge("planner_agent", "communicator_agent")    
    workflow.add_edge("communicator_agent", END)    

    return workflow.compile()

def run_streamlit_App():
    st.title("Automated Complaint Resolution")
    workflow = build_workflow()

    user_input = st.text_input("What is the complaint? :")
    if st.button("Submit"):
        if user_input:
            result = workflow.invoke(
                {
                    "user_input": user_input,
                }
            )
            st.warning(f"Severity: {result.get("severity")}")
            st.header(f"Resolution Guidelines: \n{result.get("knowledge")}")
            st.header(f"Will it be Escalated: {result.get("escalate")}")
            st.header(f"Outline of Steps: \n{result.get("plan")}")
            st.header(f"Here is response to give gack to customer: \n{result.get("response")}")
        else:
            st.error("User must provide input!")

if __name__ == "__main__":
    run_streamlit_App()
