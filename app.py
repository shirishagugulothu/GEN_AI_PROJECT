import streamlit as st
import datetime
from test_inference import get_llm_response

# Page configuration
st.set_page_config(
    page_title="LLM Playground",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state variables if they don't exist
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'model' not in st.session_state:
    st.session_state.model = "mistralai/Mistral-7B-Instruct-v0.2"

if 'theme' not in st.session_state:
    st.session_state.theme = "light"

if 'user_input' not in st.session_state:
    st.session_state.user_input = ""

# Function to get base CSS styles
def get_base_css():
    return """
    <style>
    /* Global Styles */
    .stApp {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Header Styles */
    .main-header {
        font-size: 3rem;
        background: linear-gradient(90deg, #6A11CB 0%, #2575FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
        padding: 1rem 0;
        text-shadow: 0px 2px 4px rgba(0,0,0,0.1);
    }

    /* Chat Container */
    .chat-container {
        max-width: 1000px;
        margin: 0 auto;
        padding: 1rem;
        border-radius: 1rem;
    }

    /* Message Styles */
    .chat-message {
        padding: 1.5rem;
        border-radius: 1.2rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: flex-start;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        animation: fadeIn 0.5s ease-out;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .chat-message:hover {
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        transform: translateY(-2px);
    }

    .chat-message.user {
        background: linear-gradient(135deg, #6A11CB 0%, #2575FC 100%);
        color: white;
        margin-left: 2rem;
        margin-right: 1rem;
    }

    .chat-message.assistant {
        background: linear-gradient(135deg, #FF416C 0%, #FF4B2B 100%);
        color: white;
        margin-right: 2rem;
        margin-left: 1rem;
    }

    .chat-message .avatar {
        width: 50px;
        height: 50px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-right: 1rem;
        font-size: 1.8rem;
        background-color: rgba(255,255,255,0.2);
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        flex-shrink: 0;
    }

    .chat-message .message {
        flex-grow: 1;
        line-height: 1.6;
        font-size: 1.1rem;
        word-wrap: break-word;
        overflow-wrap: break-word;
    }

    .chat-message .timestamp {
        font-size: 0.8rem;
        color: rgba(255,255,255,0.8);
        margin-top: 0.8rem;
        font-style: italic;
    }

    /* Input Area */
    .stTextArea textarea {
        border-radius: 1rem !important;
        border: 2px solid #6A11CB !important;
        padding: 1rem !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
    }

    .stTextArea textarea:focus {
        border-color: #2575FC !important;
        box-shadow: 0 0 0 2px rgba(37, 117, 252, 0.2) !important;
        outline: none !important;
    }

    /* Button Styling */
    .stButton>button {
        background: linear-gradient(90deg, #6A11CB 0%, #2575FC 100%) !important;
        color: white !important;
        border-radius: 2rem !important;
        padding: 0.5rem 2rem !important;
        font-weight: bold !important;
        border: none !important;
        transition: all 0.3s ease !important;
    }

    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2) !important;
    }

    /* Sidebar Styling */
    .sidebar-header {
        background: linear-gradient(90deg, #6A11CB 0%, #2575FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: bold;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 1rem;
        font-size: 1.8rem;
    }

    /* Selectbox styling */
    .stSelectbox > div > div {
        border-radius: 0.5rem !important;
        border: 2px solid #6A11CB !important;
    }
    </style>
    """

# Function to get dark theme CSS
def get_dark_theme_css():
    return """
    <style>
    /* Dark Theme Overrides */
    .stApp {
        background-color: #0E1117 !important;
        color: #FAFAFA !important;
    }
    
    .main-content {
        background-color: #0E1117 !important;
    }
    
    .block-container {
        background-color: #0E1117 !important;
    }
    
    .stApp > div:first-child {
        background-color: #0E1117 !important;
    }
    
    /* Target main content area */
    section.main > div {
        background-color: #0E1117 !important;
    }
    
    .main .block-container {
        background-color: #0E1117 !important;
    }
    
    /* Dark theme header */
    .main-header {
        background: linear-gradient(90deg, #8A2BE2 0%, #4169E1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Dark theme messages */
    .chat-message.user {
        background: linear-gradient(135deg, #4A148C 0%, #1A237E 100%) !important;
        color: #FAFAFA !important;
    }
    
    .chat-message.assistant {
        background: linear-gradient(135deg, #880E4F 0%, #B71C1C 100%) !important;
        color: #FAFAFA !important;
    }
    
    /* Dark theme inputs */
    .stTextArea textarea {
        background-color: #262730 !important;
        color: #FAFAFA !important;
        border-color: #4A148C !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #1A237E !important;
        box-shadow: 0 0 0 2px rgba(26, 35, 126, 0.2) !important;
    }
    
    /* Dark theme sidebar - Updated selectors */
    .css-1d391kg, .css-6qob1r, .css-1544g2n, section[data-testid="stSidebar"] {
        background-color: #262730 !important;
    }
    
    .css-1d391kg > div, .css-6qob1r > div {
        background-color: #262730 !important;
    }
    
    .sidebar-header {
        background: linear-gradient(90deg, #8A2BE2 0%, #4169E1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Dark theme buttons */
    .stButton>button {
        background: linear-gradient(90deg, #4A148C 0%, #1A237E 100%) !important;
    }
    
    /* Dark theme selectbox */
    .stSelectbox > div > div {
        background-color: #262730 !important;
        border-color: #4A148C !important;
        color: #FAFAFA !important;
    }
    
    .stSelectbox label {
        color: #FAFAFA !important;
    }
    
    /* Dark theme general text */
    .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6 {
        color: #FAFAFA !important;
    }
    
    /* Dark theme specific element targeting */
    div[data-testid="stMarkdownContainer"] {
        color: #FAFAFA !important;
    }
    
    div[data-testid="stMarkdownContainer"] p {
        color: #FAFAFA !important;
    }
    
    /* Force dark background on main content */
    .css-1y4p8pa, .css-12oz5g7, .css-1v3fvcr {
        background-color: #0E1117 !important;
    }
    </style>
    """

# Function to toggle theme
def toggle_theme():
    if st.session_state.theme == "light":
        st.session_state.theme = "dark"
    else:
        st.session_state.theme = "light"
    st.rerun()

# Function to clear chat history
def clear_chat():
    st.session_state.messages = []
    st.session_state.user_input = ""

# Function to export chat history
def export_chat():
    chat_export = "LLM Playground Chat Export\n"
    chat_export += f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    chat_export += f"Model: {st.session_state.model}\n\n"
    
    for message in st.session_state.messages:
        prefix = "🧑 You: " if message["role"] == "user" else "🤖 Bot: "
        chat_export += f"{prefix}{message['content']}\n"
        chat_export += f"Time: {message.get('timestamp', 'N/A')}\n\n"
    
    return chat_export

# Apply base CSS
st.markdown(get_base_css(), unsafe_allow_html=True)

# Apply theme-specific CSS
if st.session_state.theme == "dark":
    st.markdown(get_dark_theme_css(), unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("<h2 class='sidebar-header'>⚙️ Settings</h2>", unsafe_allow_html=True)
    
    # Model selection
    model_option = st.selectbox(
        "Select LLM Model",
        ["mistralai/Mistral-7B-Instruct-v0.2", "mistralai/Mistral-7B-Instruct-v0.1"],
        index=0
    )
    
    if model_option != st.session_state.model:
        st.session_state.model = model_option
    
    # Theme toggle
    theme_label = "🌙 Dark Mode" if st.session_state.theme == "light" else "☀️ Light Mode"
    if st.button(theme_label, key="theme_toggle"):
        toggle_theme()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat", key="clear_chat"):
        clear_chat()
        st.success("Chat cleared!")
        st.rerun()
    
    # Export chat button
    if st.session_state.messages:
        chat_text = export_chat()
        st.download_button(
            label="📥 Export Chat",
            data=chat_text,
            file_name=f"llm_chat_export_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 1rem;'>
        <h3>About</h3>
        <p>LLM Playground is a conversational AI web application powered by Hugging Face Transformers and Streamlit.</p>
        <p>Chat with state-of-the-art language models and explore their capabilities!</p>
        <br>
        <p><strong>Current Model:</strong><br>{}</p>
        <p><strong>Theme:</strong> {}</p>
    </div>
    """.format(st.session_state.model, st.session_state.theme.capitalize()), unsafe_allow_html=True)

# Main content
st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
st.markdown("<h1 class='main-header'>🧠 LLM Playground</h1>", unsafe_allow_html=True)

# Display chat messages
for message in st.session_state.messages:
    with st.container():
        role_class = "user" if message["role"] == "user" else "assistant"
        avatar_emoji = "🧑" if message["role"] == "user" else "🤖"
        
        st.markdown(f"""
        <div class="chat-message {role_class}">
            <div class="avatar">{avatar_emoji}</div>
            <div class="message">
                {message["content"]}
                <div class="timestamp">{message.get('timestamp', '')}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# User input section
st.markdown("### 💬 Your Message:")

# Fixed input handling - removed the value parameter and used on_change callback
user_input = st.text_area(
    "Type your message here...", 
    height=100, 
    key="user_input_area",
    placeholder="Ask me anything..."
)

# Create two columns for buttons
col1, col2, col3 = st.columns([1, 1, 4])

with col1:
    send_clicked = st.button("🚀 Send", key="send_button", type="primary")

with col2:
    if st.button("🔄 Clear Input", key="clear_input"):
        st.session_state.user_input = ""
        st.rerun()

# Handle send button click
if send_clicked and user_input.strip() != "":
    # Add user message to chat history with timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.messages.append({
        "role": "user", 
        "content": user_input, 
        "timestamp": timestamp
    })
    
    # Show spinner while getting response
    with st.spinner("🤖 AI is thinking..."):
        try:
            # Get AI response
            ai_response = get_llm_response(st.session_state.messages, st.session_state.model)
            
            # Add AI response to chat history with timestamp
            ai_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.messages.append({
                "role": "assistant", 
                "content": ai_response, 
                "timestamp": ai_timestamp
            })
            
        except Exception as e:
            # Handle any errors gracefully
            error_message = f"Sorry, I encountered an error: {str(e)}"
            ai_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.messages.append({
                "role": "assistant", 
                "content": error_message, 
                "timestamp": ai_timestamp
            })
    
    # Rerun to update the display and clear the input
    st.rerun()

elif send_clicked and user_input.strip() == "":
    st.warning("⚠️ Please enter a message before sending!")

# Display helpful information if no messages
if not st.session_state.messages:
    st.markdown("""
    <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, rgba(106, 17, 203, 0.1) 0%, rgba(37, 117, 252, 0.1) 100%); border-radius: 1rem; margin: 2rem 0;'>
        <h3>👋 Welcome to LLM Playground!</h3>
        <p>Start a conversation with the AI by typing a message above and clicking Send.</p>
        <p><strong>Tips:</strong></p>
        <ul style='text-align: left; max-width: 500px; margin: 0 auto;'>
            <li>Ask questions about any topic</li>
            <li>Request explanations or summaries</li>
            <li>Get help with coding or writing</li>
            <li>Have a casual conversation</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Close the chat container div
st.markdown("</div>", unsafe_allow_html=True)

# Add footer
st.markdown("""
<div style='text-align: center; padding: 2rem; margin-top: 2rem; border-top: 1px solid rgba(106, 17, 203, 0.2);'>
    <p>🤖 Powered by Hugging Face • Built with Streamlit • Made with ❤️</p>
</div>
""", unsafe_allow_html=True)