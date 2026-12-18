from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pandas as pd
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
# os.environ["OPENAI_API_KEY"] = input("Enter your OpenAPI Key: ")
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

#Initialize chat model
llm = ChatOpenAI(model="gpt-5.6-luna", api_key=os.getenv("OPENAI_API_KEY"))

loader = JSONLoader(file_path='knowledge_base.json', jq_schema='.', text_content=False)
docs = loader.load()
print(f"Loaded documents from directory: {len(docs)}")
# print(docs) #List of Document objs, each obj has page_content attr. Page content is list of dict objs that have meta data i.e. doc_id, doc_type, content
# print(docs[0].page_content)
#Split documents into chunks using RecursiveCharacterTextSplitter
doc_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=64)
split_texts = doc_splitter.split_documents(docs)
print(len(split_texts))  # Prints the number of chunks the PDF has been split into
#Generate embeddings using Hugging Face sentence transformers.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
hf_embed = HuggingFaceEmbeddings(model_name=MODEL_NAME)
#Store embeddings in a FAISS vector index
vector_store = FAISS.from_documents(split_texts, hf_embed)
#Convert to a retriever for LCEL chains
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

class CustomerDB():
#Load churn data into a CustomerDB class
    df = pd.read_csv("complaints_test.csv")

    data = df 

    #Implement get_context(customer_id) to fetch profile and churn details
    @classmethod
    def get_context(cls, complaint_id: str) -> str:
        # 1. Handle blank or non-numeric input safely
        try:
            cid = int(str(complaint_id).strip())
        except (ValueError, TypeError):
            return f"Invalid complaint_id format: '{complaint_id}'. No complaint found."

        # 2. Filter DataFrame and check if any row matched
        filtered_df = cls.data[cls.data["complaint_id"] == cid]
        if filtered_df.empty:
            return f"Not able to find details for complaint_id: {cid}."

        # 3. Use .iloc[0] (positional index) instead of [0] (label index)
        row = filtered_df.iloc[0]
        context = "Complaint Details: \n"
        for column in filtered_df.columns:
            context += f"{column}: {row[column]}\n"
        return context

#Using CharPromptTemplate
base_prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful assistant. \n"
     "Provided context on the customer complaint, answer the question with citations based on the resolution guidelines"
     "If the answer is not in the guidelines, say you don't know.\n"
     "If the user profile can't be found, request the user to provide valid CustomerId"
     "Context: {context}"
     "Resolution Guidelines: {guidelines}"
     ),
    ("placeholder", "{history}"),
    ("human", "{input}")
])

#Using CharPromptTemplate
rag_base_prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful assistant that provides guidelines for resolving consumer complaints about agricultural services.\n"
     "When the user provides input, answer the question based on the resolution guidelines, and provide citations with respect to the appropriate document id.\n"
     "If the answer is not in the guidelines, say you don't know.\n"
     "Resolution Guidelines: {guidelines}"
     ),
    ("human", "{input}")
])


store = {}

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

#takes session id from config and calls lambda to get ChatMessageHistory(), then reads history.messages i.e List of HumanMessage & AIMessage objs
#Every user gets different session history
def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

#Build a question-answering system using the GPT-3.5 Turbo model to retrieve answers from text chunks
def build_chain():
    #RunnableWithMessageHistory automatically loads/injects/save 'history' so you never pass 'history' manually into chain.invoke()
    return RunnableWithMessageHistory(
        #RunnablePassthrough.assign preserves the existing dict keys
        #RunnablePassthrough.assign takes the respective keys from input dic, and create news keys context/guidelines
        RunnablePassthrough.assign(
        context=itemgetter("customer_id") | RunnableLambda(CustomerDB.get_context),
        # Extract the "input" string from the dict before passing to retriever
        guidelines=itemgetter("input") | retriever | format_docs
    ) | base_prompt | llm | StrOutputParser(),
        get_session_history, 
        input_messages_key="input",
        history_messages_key="history", #automatically injects "history": history.messages into dict before passing to RunnablePassthrough.assign
    )

def build_rag_chain():
        #RunnablePassthrough.assign preserves the existing dict keys
        #RunnablePassthrough.assign takes the respective keys from input dic, and create news keys context/guidelines
        return RunnablePassthrough.assign(
        # Extract the "input" string from the dict before passing to retriever
        guidelines=itemgetter("input") | retriever | format_docs
    ) | rag_base_prompt | llm | StrOutputParser()

# response = build_rag_chain().invoke({"input": "What is the standard protocol for late deliveries or delivery delays?"})
# print(response)