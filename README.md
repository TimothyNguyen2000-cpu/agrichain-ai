# agrichain-ai

## Business Introduction
The agricultural supply chain industry faces a growing challenge in managing large volumes of customer complaints arising from delivery delays, damaged goods, pricing discrepancies, and quality issues. Traditional complaint management systems rely heavily on manual intervention, causing slow resolution times, inconsistent responses, and high operational costs.

The AgriChain AI Complaint Resolution System provides an intelligent, end-to-end automation framework that uses machine learning, Retrieval Augmented Generation (RAG), and multi-agent AI to handle customer complaints faster and more accurately.

By integrating deep learning for classification, semantic search for knowledge retrieval, and LangGraph-based AI agents for resolution planning, AgriChain enables organizations to process complaints in real time, reduce escalation rates, and improve customer satisfaction.

## Problem Statement
Design and develop an AI-powered complaint management platform for the agricultural supply chain that automates the complete resolution process.

The system should:

- Classify incoming complaints into predefined categories using an ANN classifier
- Retrieve relevant policies, SOPs, or passed resolutions using a RAG knowledge base built with FAISS
- Employ agentic AI (LangGraph + LangChain) for workflow automation, including severity analysis, investigation, planning, and communication
- Present all outputs via interactive dashboards and support deployment with Docker

The objective is to create a scalable, intelligent solution that transforms complaint handling from reactive management to proactive, AI-assisted resolution.

## Tasks

### Task 1: Data preparation and exploration

- Load complaint datasets from the `data/raw` folder
- Perform preprocessing, including text normalization, stopword removal, and category encoding
- Analyze complaint types, frequency, and resolution outcomes
- Visualize complaint trends by region, channel, and time period
- Identify imbalanced categories and prepare balanced datasets for training

### Task 2: Machine learning and knowledge base development

- Generate sentence embeddings using `MiniLM-L6-v2` or similar models
- Train an Artificial Neural Network (ANN) classifier to categorize complaints (8 categories, >85% accuracy)
- Evaluate the model using precision, recall, F1-score, and a confusion matrix
- Create a RAG knowledge base using FAISS to index SOPs and historical resolutions
- Test the retrieval process for semantic relevance and response accuracy

### Task 3: Agentic AI system development

- Define and configure five specialized agents:
  - **Analyzer Agent** – assesses complaint severity
  - **Investigator Agent** – retrieves relevant knowledge via RAG
  - **Planner Agent** – outlines resolution steps
  - **Communicator Agent** – drafts customer-ready responses
  - **Escalation Manager** – identifies high-risk or unresolved cases
- Build the LangGraph workflow to coordinate agent interactions
- Test multi-agent performance using sample complaints
- Generate structured resolution reports and recommendations

### Task 4: Visualization and deployment

- Build four Streamlit applications:
  - **EDA Dashboard** – data insights and complaint trends
  - **Complaint Classifier** – real-time categorization
  - **RAG Knowledge Assistant** – semantic search chatbot
  - **LangGraph Multi-Agent System** – end-to-end automation view
- Expose backend services through FastAPI (if applicable)
- Containerize applications using Docker and orchestrate using `docker-compose.yml`
- Deploy locally and verify accessibility on ports `8501–8504`
