import streamlit as st
from main import chatbot, retrieve_all_threads, initialize_rag_database
from langchain_core.messages import HumanMessage, AIMessage
from datetime import datetime

# 1. Page Configuration MUST remain on top
st.set_page_config(
    page_title="Ask me anything",
    page_icon="🚀"
)

# **************************************** Utility Functions *************************

def generate_thread_id():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []
    st.rerun()

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

# **************************************** Session Setup ******************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

# FIX 2: State tracker to prevent infinite file processing loops on chat reruns
if 'processed_files' not in st.session_state:
    st.session_state['processed_files'] = set()

add_thread(st.session_state['thread_id'])


# **************************************** Sidebar UI *********************************

st.sidebar.title("CHAT WITH ME")

# Expander layout holds state perfectly without breaking UX flows
with st.sidebar.expander("📁 Upload Knowledge Base File", expanded=False):
    from upload_files import upload_any_files
    
    uploaded_file = st.file_uploader(
        "Choose a file to copy to the server", 
        type=["txt", "pdf", "csv", "docx"], # Matches the formats added to your dynamic parser
        key="kb_uploader"
    )

    if uploaded_file is not None:
        # Generate a unique key based on file name and current size
        file_state_key = f"{uploaded_file.name}_{uploaded_file.size}"
        
        # Check tracking state before spending compute resources
        if file_state_key not in st.session_state['processed_files']:
            with st.spinner("Uploading and saving file..."):
                destination_path = upload_any_files(uploaded_file)
                
            with st.spinner("Updating RAG database index..."):
                initialize_rag_database(destination_path)
                
            # Log the key to ensure it only fires once per unique upload instance
            st.session_state['processed_files'].add(file_state_key)
            st.success(f"Success! Indexed: {uploaded_file.name}")
        else:
            st.info(f"ℹ️ {uploaded_file.name} is already indexed and ready.")


if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('Conversation history')

if st.session_state['chat_threads']:
    reversed_threads = st.session_state['chat_threads'][::-1]
    default_index = reversed_threads.index(st.session_state['thread_id']) if st.session_state['thread_id'] in reversed_threads else 0
    
    selected_thread = st.sidebar.selectbox(
        "Select Conversation History",
        options=reversed_threads,
        index=default_index
    )
    
    if selected_thread != st.session_state['thread_id']:
        st.session_state['thread_id'] = selected_thread
        messages = load_conversation(selected_thread)
        temp_messages = []
        for msg in messages:
            role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        st.session_state['message_history'] = temp_messages
        st.rerun()


# **************************************** Main UI ************************************

# Loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

    with st.chat_message('assistant'):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
