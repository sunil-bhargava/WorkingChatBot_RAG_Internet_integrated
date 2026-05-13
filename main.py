import os
import sqlite3
import random
import requests
from datetime import datetime
from typing import TypedDict, Annotated
from dotenv import load_dotenv

# LangGraph & Core
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

# LangChain Models & Messages
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOllama
# FIX 1: Imported SystemMessage to properly prompt tool selection
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

# Vector Store & RAG Components
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader, Docx2txtLoader
from duckduckgo_search import DDGS

# Load environment variables
load_dotenv()
curDate = datetime.now().strftime("%Y-%m-%d")
os.environ["LANGSMITH_PROJECT"] = f"CHATBOT-RAG-{curDate}"
api_key = os.getenv('GROQ_API_KEY')

# Initialize LLM
llm = ChatGroq(model="qwen/qwen3-32b", api_key=api_key)

# =========================================================================
# RAG VECTOR STORE SETUP
# =========================================================================
embeddings = OllamaEmbeddings(model="llama3.2")
PERSIST_DIR = "./chroma_db"

def initialize_rag_database(file_path: str):
    """Loads text, PDF, CSV, or DOCX documents, chunks them, and indexes into a vector database."""
    if not os.path.exists(file_path):
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("Company policies: Remote work is permitted on Fridays. Support email is support@company.com.")
            
    _, file_extension = os.path.splitext(file_path.lower())

    if file_extension == '.pdf':
        loader = PyPDFLoader(file_path)
    elif file_extension == '.csv':
        loader = CSVLoader(file_path, csv_args={"delimiter": ","})
    elif file_extension in ['.docx', '.doc']:
        loader = Docx2txtLoader(file_path)
    elif file_extension in ['.txt', '.md']:
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        try:
            loader = TextLoader(file_path, encoding="utf-8")
        except Exception:
            raise ValueError(f"Unsupported file format: {file_extension}.")

    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    return vector_store

# Build/connect index targeting your business or knowledge base text file
vector_db = initialize_rag_database("knowledge_base.txt")
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# =========================================================================
# DEFINE TOOLS (Web Search + Local Document Retrieval)
# =========================================================================
@tool
def document_retrieval_search(query: str) -> str:
    """Search internal company documentation, knowledge bases, and private files.
    
    Use this tool when the user asks about local business policies, private data, 
    internal guidelines, or specific documentation saved in the knowledge base.
    """
    docs = retriever.invoke(query)
    formatted_docs = []
    for i, doc in enumerate(docs):
        formatted_docs.append(f"[Result {i+1}]: {doc.page_content}")
    return "\n\n".join(formatted_docs)

@tool
def internet_search(query: str) -> str:
    """Search the internet for real-time information, facts, or current events.
    # ROLE AND PURPOSE
    You are a real-time information retrieval assistant. Your purpose is to supplement your knowledge base with current, accurate, and external public data.

    # TOOL TRIGGER CONDITIONS
    Use this tool ONLY when the user query explicitly or implicitly requires:
    * **Recent News:** Breaking events, newly released articles, or unfolding situations.
    * **Current External Public Data:** Stock prices, weather updates, live sports scores, or economic indicators.
    * **Global Topics:** Public knowledge, factual validations, or events occurring outside internal business domains.

    # OPERATIONAL RULES
    1. **Prioritise Recency:** Always search for the most up-to-date sources available.
    2. **Handle Ambiguity:** If the user's intent is unclear, use minimal, precise search terms to find the context.
    3. **Internal vs. External:** Do NOT trigger this tool for internal company policies, proprietary databases, or private business information.
    """
    # FIX 2: Wrapped the generator execution in a list context and added standard parameters to bypass API failures
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
            
        if not results:
            return "No real-time web results found for this query."
            
        output = []
        for i, r in enumerate(results):
            title = r.get("title", "No Title")
            link = r.get("href", "No Link")
            body = r.get("body", "No Snippet Content Available")
            output.append(f"[Web Result {i+1}]:\nTitle: {title}\nURL: {link}\nContent: {body}\n---")
        return "\n".join(output)
    except Exception as e:
        return f"Error gathering real-time web results: {str(e)}"

# Combine tools into routing list
tools = [document_retrieval_search, internet_search]
llm_with_tools = llm.bind_tools(tools)

# =========================================================================
# GRAPH CONFIGURATION
# =========================================================================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    
    # FIX 3: Programmatically injecting systemic time context as a SystemMessage 
    # to guide LangGraph's routing engine on what needs internet search vs vector lookups
    system_message = SystemMessage(
        content=f"Current date context: {datetime.now().strftime('%B %d, %Y')}. "
                f"You have access to internet search for recent dates/news and local search for company policies. "
                f"Always route appropriately using the tools provided."
    )
    
    # Prepend the system instructions safely to the conversational loop
    payload = [system_message] + messages
         
    response = llm_with_tools.invoke(payload)
    return {'messages': [response]}

tool_node = ToolNode(tools)        

conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge("tools", "chat_node")  

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    try:
        all_threads = set()
        for checkpoint in checkpointer.list(None):
            all_threads.add(checkpoint.config['configurable']['thread_id'])
        return list(all_threads)
    except Exception:
        return []
