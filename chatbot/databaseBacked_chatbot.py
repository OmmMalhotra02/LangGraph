import streamlit as st
from backend_withDB import chatbot,return_all_threads 
from langchain_core.messages import HumanMessage
import uuid

def generate_threadId():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    thread_id= generate_threadId()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chats_threads']:
        st.session_state['chats_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    messages = state.values.get('messages', [])

    temp_messages = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        else:
            role = "assistant"

        temp_messages.append({
            "role": role,
            "content": msg.content
        })

    return temp_messages


# **** Session setup ****
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_threadId()

if 'chats_threads' not in st.session_state:
    st.session_state['chats_threads'] = return_all_threads()

add_thread(st.session_state['thread_id'])

#  **** Sidebar UI ****

st.sidebar.title('Threading chatbot')
if st.sidebar.button('New chat'):
    reset_chat()
st.sidebar.header('My conversations')
# st.sidebar.text(st.session_state['thread_id'])

for thread_id in st.session_state['chats_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        st.session_state['message_history'] = load_conversation(thread_id)


# Display chat history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})

    # display the user input on UI
    with st.chat_message('user'):
        st.text(user_input)

    # display message in stream and same time instead of invoke, use chatbot.stream to get repsonse from llm
    with st.chat_message('assistant'):
        response = ""
        stream = chatbot.stream(
        {'messages': [HumanMessage(content=user_input)]},
        config={'configurable': {'thread_id': st.session_state['thread_id']}},
        stream_mode='messages')
        
        placeholder = st.empty()
        
        for message_chunk, metadata in stream:
            if message_chunk.content:
                response += message_chunk.content
                placeholder.markdown(response)

    st.session_state['message_history'].append({'role': 'assistant', 'content': response})