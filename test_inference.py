import os
import textwrap
import json
import logging
import requests # type: ignore
import time
from huggingface_hub import InferenceClient # type: ignore
from keys import huggingface_token  # Ensure you have a keys.py file with your Hugging Face token

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set Hugging Face token as environment variable
os.environ["HF_TOKEN"] = huggingface_token
HF_TOKEN = os.environ.get("HF_TOKEN")

def get_llm_response(messages, model_name="mistralai/Mistral-7B-Instruct-v0.2", max_length=1024, temperature=0.7):
    """
    Get a response from the LLM model using the Hugging Face Inference API.
    
    Args:
        messages (list): List of message dictionaries with 'role' and 'content' keys
        model_name (str): Name of the Hugging Face model to use
        max_length (int): Maximum length of the generated text
        temperature (float): Sampling temperature
        
    Returns:
        str: The model's response
    """
    if not HF_TOKEN:
        return "Error: Hugging Face token not found. Please set your HF_TOKEN environment variable."
    
    try:
        logger.info(f"Making API request to model: {model_name}")
        
        # Prepare messages for the API
        api_messages = []
        for msg in messages:
            if msg["role"] in ["user", "assistant", "system"]:
                api_messages.append({
                    "role": msg["role"],
                    "content": str(msg["content"])
                })
        
        # Add system message if not present
        if not any(msg["role"] == "system" for msg in api_messages):
            api_messages.insert(0, {
                "role": "system", 
                "content": "You are a helpful, friendly, and knowledgeable AI assistant. Provide clear, accurate, and engaging responses."
            })
        
        # Try using the Inference Client first
        try:
            client = InferenceClient(token=HF_TOKEN)
            response = client.chat_completion(
                model=model_name,
                messages=api_messages,
                max_tokens=max_length,
                temperature=temperature,
                top_p=0.95,
                stream=False
            )
            
            assistant_response = extract_response_content(response)
            if assistant_response and assistant_response.strip():
                return clean_response(assistant_response)
                
        except Exception as client_error:
            logger.warning(f"InferenceClient failed: {str(client_error)}, trying direct API call...")
            
            # Fallback to direct API call
            return make_direct_api_call(api_messages, model_name, max_length, temperature)
            
    except Exception as e:
        logger.error(f"Error in get_llm_response: {str(e)}")
        return handle_api_error(str(e), model_name)

def make_direct_api_call(messages, model_name, max_tokens, temperature):
    """
    Make a direct API call to Hugging Face Inference API as fallback.
    """
    try:
        api_url = f"https://api-inference.huggingface.co/models/{model_name}"
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }
        
        # For models that support chat format
        if "instruct" in model_name.lower() or "chat" in model_name.lower():
            # Try chat completion format first
            payload = {
                "inputs": format_chat_prompt(messages),
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": 0.95,
                    "repetition_penalty": 1.1,
                    "return_full_text": False,
                    "do_sample": True
                },
                "options": {
                    "wait_for_model": True,
                    "use_cache": False
                }
            }
        else:
            # Fallback to text generation format
            payload = {
                "inputs": format_chat_prompt(messages),
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": 0.95,
                    "do_sample": True,
                    "return_full_text": False
                },
                "options": {
                    "wait_for_model": True
                }
            }
        
        logger.info(f"Making direct API call to: {api_url}")
        
        # Make the request with timeout
        response = requests.post(
            api_url, 
            headers=headers, 
            json=payload, 
            timeout=60
        )
        
        logger.info(f"API response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            logger.info(f"API response type: {type(result)}")
            
            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict):
                    if 'generated_text' in result[0]:
                        generated_text = result[0]['generated_text']
                    elif 'text' in result[0]:
                        generated_text = result[0]['text']
                    else:
                        generated_text = str(result[0])
                else:
                    generated_text = str(result[0])
            elif isinstance(result, dict):
                if 'generated_text' in result:
                    generated_text = result['generated_text']
                elif 'text' in result:
                    generated_text = result['text']
                else:
                    generated_text = str(result)
            else:
                generated_text = str(result)
            
            return clean_response(generated_text)
            
        elif response.status_code == 503:
            return "🔄 The model is currently loading. This may take a few minutes. Please try again shortly."
        elif response.status_code == 429:
            return "🚫 Rate limit exceeded. Please wait a moment before trying again."
        elif response.status_code == 401:
            return "❌ Authentication error. Please check your Hugging Face token."
        elif response.status_code == 404:
            return f"❌ Model '{model_name}' not found. Please try a different model."
        else:
            error_detail = response.text if response.text else "Unknown error"
            return f"❌ API error ({response.status_code}): {error_detail}"
            
    except requests.exceptions.Timeout:
        return "⏱️ Request timed out. The model might be busy. Please try again."
    except requests.exceptions.ConnectionError:
        return "🌐 Connection error. Please check your internet connection."
    except Exception as e:
        logger.error(f"Direct API call failed: {str(e)}")
        return f"❌ Unexpected error: {str(e)}"

def extract_response_content(response):
    """
    Extract the actual content from various response formats.
    """
    try:
        # Case 1: Response is a ChatCompletionResponse object with choices
        if hasattr(response, 'choices') and len(response.choices) > 0:
            choice = response.choices[0]
            if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                return choice.message.content
            elif hasattr(choice, 'text'):
                return choice.text
        
        # Case 2: Response is a dictionary
        if isinstance(response, dict):
            if 'choices' in response and len(response['choices']) > 0:
                choice = response['choices'][0]
                if isinstance(choice, dict):
                    if 'message' in choice and 'content' in choice['message']:
                        return choice['message']['content']
                    elif 'text' in choice:
                        return choice['text']
            
            if 'generated_text' in response:
                return response['generated_text']
            elif 'output' in response:
                return response['output']
            elif 'text' in response:
                return response['text']
        
        # Case 3: Response is a string
        if isinstance(response, str):
            try:
                response_dict = json.loads(response)
                return extract_response_content(response_dict)
            except json.JSONDecodeError:
                return response
        
        # Case 4: Response is a list
        if isinstance(response, list) and len(response) > 0:
            return extract_response_content(response[0])
        
        return str(response)
        
    except Exception as e:
        logger.error(f"Error extracting response content: {str(e)}")
        return str(response)

def format_chat_prompt(messages):
    """
    Format the conversation history into a prompt suitable for instruction models.
    """
    formatted_prompt = ""
    
    for message in messages:
        role = message.get("role", "").lower()
        content = message.get("content", "")
        
        if not content or role not in ["user", "assistant", "system"]:
            continue
            
        if role == "system":
            formatted_prompt += f"System: {content}\n\n"
        elif role == "user":
            formatted_prompt += f"Human: {content}\n\n"
        elif role == "assistant":
            formatted_prompt += f"Assistant: {content}\n\n"
    
    # Add prompt for assistant response
    if messages and messages[-1].get("role") == "user":
        formatted_prompt += "Assistant:"
    
    return formatted_prompt.strip()

def clean_response(response):
    """
    Clean and format the model's response.
    """
    if not response:
        return "I'm sorry, I couldn't generate a response. Please try again."
    
    if not isinstance(response, str):
        response = str(response)
        
    cleaned = response.strip()
    
    # Remove common model artifacts
    patterns_to_remove = [
        "[/INST]", "</s>", "<s>", "[INST]", "Human:", "Assistant:", "System:",
        "User:", "Bot:", "AI:", "<|endoftext|>", "<|im_end|>", "<|im_start|>",
        "###", "---"
    ]
    
    # Clean from beginning and end
    for pattern in patterns_to_remove:
        while cleaned.startswith(pattern):
            cleaned = cleaned[len(pattern):].strip()
        while cleaned.endswith(pattern):
            cleaned = cleaned[:-len(pattern)].strip()
    
    # Remove repeated assistant prefixes that might appear
    prefixes = ["Assistant:", "AI:", "Bot:", "Response:"]
    for prefix in prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()
            break
    
    # Clean up whitespace while preserving paragraph structure
    lines = cleaned.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line:
            cleaned_lines.append(line)
        elif cleaned_lines and cleaned_lines[-1] != "":  # Preserve paragraph breaks
            cleaned_lines.append("")
    
    # Remove trailing empty lines
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    
    cleaned = '\n'.join(cleaned_lines)
    
    if not cleaned or cleaned.isspace():
        return "I apologize, but I wasn't able to generate a proper response. Could you please try rephrasing your question?"
    
    # Wrap long paragraphs for better readability
    paragraphs = cleaned.split('\n\n')
    wrapped_paragraphs = []
    
    for paragraph in paragraphs:
        if len(paragraph) > 100:
            wrapped = textwrap.fill(paragraph, width=100, break_long_words=False, break_on_hyphens=False)
        else:
            wrapped = paragraph
        wrapped_paragraphs.append(wrapped)
    
    return '\n\n'.join(wrapped_paragraphs)

def handle_api_error(error_message, model_name):
    """
    Handle different types of API errors with user-friendly messages.
    """
    error_lower = error_message.lower()
    
    if "401" in error_lower or "unauthorized" in error_lower or "invalid token" in error_lower:
        return "❌ Error: Invalid or expired Hugging Face token. Please check your token permissions and try again."
    elif "404" in error_lower or "not found" in error_lower:
        return f"❌ Error: Model '{model_name}' not found or not accessible. Please try a different model."
    elif "timeout" in error_lower:
        return "⏱️ Error: Request timed out. The model might be busy. Please try again in a moment."
    elif "rate limit" in error_lower or "429" in error_lower:
        return "🚫 Error: Rate limit exceeded. Please wait a moment before trying again."
    elif "connection" in error_lower or "network" in error_lower:
        return "🌐 Error: Network connection issue. Please check your internet connection and try again."
    elif "model is currently loading" in error_lower or "503" in error_lower:
        return "⏳ The model is currently loading. Please wait a few moments and try again."
    elif "insufficient quota" in error_lower or "quota" in error_lower:
        return "💳 Error: Insufficient API quota. Please check your Hugging Face account limits."
    elif "model too large" in error_lower:
        return "📦 Error: Model is too large for the current request. Try reducing the message length."
    else:
        return f"❌ Unexpected error occurred: {error_message}. Please try again or contact support if the issue persists."

def test_connection():
    """
    Test the connection to Hugging Face API.
    """
    if not HF_TOKEN:
        logger.error("No HF_TOKEN found")
        return False
        
    try:
        # Test with a simple API call
        api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": "Hello, can you respond with 'Test successful'?",
            "parameters": {
                "max_new_tokens": 20,
                "temperature": 0.1
            },
            "options": {
                "wait_for_model": True
            }
        }
        
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)
        
        if response.status_code == 200:
            logger.info("Connection test successful")
            return True
        elif response.status_code == 503:
            logger.info("Model is loading, but connection is valid")
            return True
        else:
            logger.error(f"Connection test failed with status: {response.status_code}")
            return False
            
    except Exception as e:
        logger.error(f"Connection test failed: {str(e)}")
        return False

def validate_token():
    """
    Validate the Hugging Face token.
    """
    if not HF_TOKEN:
        return False, "No token provided"
        
    try:
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}"
        }
        
        # Test token with a simple API endpoint
        response = requests.get("https://huggingface.co/api/whoami", headers=headers, timeout=10)
        
        if response.status_code == 200:
            user_info = response.json()
            logger.info(f"Token validated for user: {user_info.get('name', 'Unknown')}")
            return True, "Token is valid"
        else:
            return False, f"Token validation failed: {response.status_code}"
            
    except Exception as e:
        return False, f"Token validation error: {str(e)}"

# For testing purposes
if __name__ == "__main__":
    print("🔍 Testing Hugging Face API connection...")
    
    # Validate token first
    is_valid, message = validate_token()
    if is_valid:
        print(f"✅ Token validation: {message}")
    else:
        print(f"❌ Token validation failed: {message}")
        exit(1)
    
    # Test connection
    if test_connection():
        print("✅ API connection successful!")
    else:
        print("❌ API connection failed!")
        print("This might be due to:")
        print("- Model is currently loading (try again in a few minutes)")
        print("- Rate limiting (wait a moment and try again)")
        print("- Network connectivity issues")
        exit(1)
    
    # Test actual response
    print("\n🤖 Testing LLM response...")
    test_messages = [
        {"role": "user", "content": "Hello! Can you tell me a fun fact about space?"}
    ]
    
    response = get_llm_response(test_messages, "mistralai/Mistral-7B-Instruct-v0.2")
    print("Model response:")
    print("-" * 50)
    print(response)
    print("-" * 50)
    
    if response.startswith("❌") or response.startswith("🔄") or response.startswith("⏱️"):
        print("\n⚠️  Response indicates an error. Please check the issues above.")
    else:
        print("\n✅ Test completed successfully!")