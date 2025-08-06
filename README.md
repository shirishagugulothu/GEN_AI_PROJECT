# LLM Playground - Conversational AI Web Application

## 📌 Overview

LLM Playground is a fully functional Conversational AI Web Application powered by Hugging Face Transformers and designed with Streamlit. The app allows users to chat with Large Language Models (LLMs) similar to ChatGPT, featuring a clean UI, chat history, model selection, and export functionality.

## 🧰 Features

- **LLM Integration**: Connect to Mistral AI models via Hugging Face Inference API
- **Conversational Flow**: Natural chat experience with preserved conversation history
- **Clean UI**: Responsive design with Streamlit
- **Model Selection**: Choose between different Mistral model versions
- **Chat Avatars**: Visual distinction between user (🧑) and AI (🤖) messages
- **Markdown Formatting**: Rich text formatting in messages
- **Export Functionality**: Download your conversations as text files
- **Enhanced Features**:
  - Time/date stamps for each message
  - Light/dark theme toggle
  - Animated typing indicator

## 📂 Project Structure

```
LLM_Playground/
├── app.py              # Main Streamlit application with UI and chat logic
├── test_inference.py   # Backend utility for managing conversations with models
├── requirements.txt    # Required libraries for installation
└── README.md           # Project documentation
```

## 🚀 Installation & Setup

1. **Clone the repository**

2. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

3. **Set up your Hugging Face token**
   - Create an account on [Hugging Face](https://huggingface.co/) if you don't have one
   - Generate an API token from your profile settings
   - Replace `your_hugging_face_token_here` in `test_inference.py` with your actual token
   - For better security, consider using environment variables:
     ```python
     # In test_inference.py
     HF_TOKEN = os.environ.get("HF_TOKEN")
     ```

4. **Run the application**
   ```
   streamlit run app.py
   ```

## 💬 Usage

1. Type your message in the text area at the bottom of the screen
2. Click "Send" to submit your message
3. The AI will process your message and respond
4. Continue the conversation as long as you like
5. Use the sidebar to:
   - Select different LLM models
   - Toggle between light and dark themes
   - Clear the chat history
   - Export your conversation as a text file

## 🧪 Sample Conversation

```
🧠 LLM Playground

💬 You: What is the capital of France?
🤖 Bot: The capital of France is Paris.

💬 You: What's famous about it?
🤖 Bot: Paris is known for the Eiffel Tower, cafes, fashion, and rich history.
```

## 📦 Tech Stack

- Python 3.10+
- Streamlit
- Hugging Face Transformers
- huggingface_hub
- textwrap

## 🔧 Customization

- **Add more models**: Extend the model selection dropdown in `app.py`
- **Customize UI**: Modify the CSS in the `st.markdown` section of `app.py`
- **Adjust model parameters**: Change generation parameters in `get_llm_response()` in `test_inference.py`

## ⚠️ Important Notes

- The free tier of Hugging Face Inference API has rate limits
- Large conversations may take longer to process
- Make sure to keep your API token secure