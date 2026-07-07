from dotenv import load_dotenv
load_dotenv()
import os
import streamlit as st
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_mistralai import MistralAIEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

# =========================================================
# Page Config
# =========================================================
st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

# =========================================================
# Custom CSS for a clean, professional look
# =========================================================
st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }
    .stChatMessage {
        border-radius: 12px;
    }
    .app-header {
        text-align: center;
        padding: 1.2rem 0 0.5rem 0;
    }
    .app-header h1 {
        font-size: 2.1rem;
        margin-bottom: 0.2rem;
        color: #1f2937;
    }
    .app-header p {
        color: #6b7280;
        font-size: 1rem;
        margin-top: 0;
    }
    .badge {
        display: inline-block;
        background: #eef2ff;
        color: #4338ca;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 6px;
    }
    footer {visibility: hidden;}
    .footer-credit {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        text-align: center;
        padding: 8px 0;
        background: rgba(247, 249, 252, 0.95);
        font-size: 0.85rem;
        color: #6b7280;
        border-top: 1px solid #e5e7eb;
        z-index: 100;
    }
    .footer-credit a {
        color: #4338ca;
        text-decoration: none;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Cached resources: embedding model, retrievers, LLM, graph
# (identical functionality to the original script, just cached
# so Streamlit doesn't rebuild them on every rerun)
# =========================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    return MistralAIEmbeddings(model='mistral-embed-2312')


embedding_model = get_embedding_model()


# Step 1 Building the Rag Retrievers
def build_retriever(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunk_docs = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(
        documents=chunk_docs,
        embedding=embedding_model
    )
    retriever = vectorstore.as_retriever(search_type='mmr', search_kwargs={"k": 4, 'fetch_k': 20, 'lambda_mult': 0.5})
    return retriever


@st.cache_resource(show_spinner="Indexing academic handbook...")
def get_academic_retriever():
    return build_retriever("documents/academics_handbook.pdf")


@st.cache_resource(show_spinner="Indexing fee structure...")
def get_fee_retriever():
    return build_retriever("documents/fee_structure.pdf")


@st.cache_resource(show_spinner="Warming up the LLM...")
def get_llm():
    return ChatGroq(model='llama-3.3-70b-versatile', temperature=0.4)


academic_retriever = get_academic_retriever()
fee_retriever = get_fee_retriever()
LLM = get_llm()


# Step 2 State
class State(TypedDict):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


# Steps Nodes
def classifier_node(state: State) -> dict:
    """Look at the latest HumanMessage and decide which path to take"""
    last_message = state['messages'][-1].content
    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic', 'fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendance, exams, grading, credits, "
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for questions about tuition, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "the college rules or fee.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, fee, or general."
    )
    reponse = LLM.invoke(prompt)
    category = reponse.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {'query_type': category}


def academic_node(state: State) -> dict:
    """Returns a dictionary which is the retrieved context of the question related to the
    academic section using the Academic PDF"""
    query = state["messages"][-1].content
    docs = academic_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    return {'retrieved_context': context}


def fee_node(state: State) -> dict:
    """Returns a dictionary which is the retrieved context of the question related to the
    fees section using the Fees PDF"""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    return {'retrieved_context': context}


def general_node(state: State) -> dict:
    """Answer Directly using LLM's Knowledge, no retrieval needed"""
    return {'retrieved_context': "NO_RETRIEVAL_NEEDED"}


def response_node(state: State) -> dict:
    """Generates the final answer, personalized using the student's programme."""
    query = state["messages"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {programme} student. "
            f"Answer this question using your own general knowledge:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student. "
            f"Use the following context from the official college documents to answer "
            f"the question accurately. If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )

    response = LLM.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}


# step 4 router function
def route_query(state: State):
    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state['query_type'] == 'fee':
        return "fee_rag"
    else:
        return "general"


# step Build Graph
@st.cache_resource(show_spinner="Building the LangGraph workflow...")
def build_graph():
    graph = StateGraph(State)
    graph.add_node("Classifier", classifier_node)
    graph.add_node("academic_rag", academic_node)
    graph.add_node("fee_rag", fee_node)
    graph.add_node("general", general_node)
    graph.add_node("Response", response_node)

    # edges
    graph.add_edge(START, "Classifier")
    graph.add_conditional_edges(
        "Classifier", route_query
    )
    graph.add_edge("academic_rag", "Response")
    graph.add_edge("fee_rag", "Response")
    graph.add_edge("general", "Response")
    graph.add_edge("Response", END)

    return graph.compile()


app = build_graph()

# =========================================================
# Streamlit Session State
# =========================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": str}

if "programme" not in st.session_state:
    st.session_state.programme = None

# =========================================================
# Sidebar - Programme Selection & Info
# =========================================================
with st.sidebar:
    st.markdown("### 🎓 Student Profile")
    programme_choice = st.radio(
        "Select your programme:",
        options=["BCA", "BBA", "B.com (H)"],
        index=None if st.session_state.programme is None else
        ["BCA", "BBA", "B.com (H)"].index(st.session_state.programme),
        key="programme_radio",
    )

    if programme_choice:
        st.session_state.programme = programme_choice

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.write(
        "This assistant answers questions about **academics**, **fees**, "
        "and general queries using a LangGraph-powered routing pipeline "
        "backed by your college's official documents."
    )

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# =========================================================
# Header
# =========================================================
st.markdown(
    """
    <div class="app-header">
        <h1>🎓 College Assistant</h1>
        <p>Your AI guide for academics, fees, and everything in between</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.programme:
    st.markdown(
        f"<div style='text-align:center;'><span class='badge'>Programme: {st.session_state.programme}</span></div>",
        unsafe_allow_html=True,
    )

st.write("")

# =========================================================
# Guard: require programme selection before chatting
# =========================================================
if not st.session_state.programme:
    st.info("👈 Please select your programme from the sidebar to get started.")
else:
    # Render chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_query = st.chat_input("Ask about academics, fees, or anything else...")

    if user_query:
        # Show user message immediately
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Run the LangGraph pipeline (unchanged logic)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = app.invoke({
                    'programme': st.session_state.programme,
                    "messages": [("human", user_query)]
                })
                answer = result['messages'][-1].content
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# =========================================================
# Footer Credit
# =========================================================
st.markdown(
    """
    <div class="footer-credit">
        Made by <strong>Gaurav Gupta</strong> &nbsp;|&nbsp;
        <a href="https://www.linkedin.com/in/gaurav-gupta-79754a377" target="_blank">LinkedIn</a>
    </div>
    """,
    unsafe_allow_html=True,
)