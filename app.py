"""
LiteLLM Proxy for AnythingLLM
Provides OpenAI-compatible API for Continue.dev integration
"""

from flask import Flask, request, jsonify, Response
import requests
import json
import time
from datetime import datetime
import hashlib

app = Flask(__name__)

# Lazy load sentence-transformers for embeddings
embedding_model = None

def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading embedding model (all-MiniLM-L6-v2)...")
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("Embedding model loaded successfully!")
        except ImportError:
            print("Warning: sentence-transformers not installed. Embeddings will not be available.")
            print("Install with: pip install sentence-transformers")
            return None
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            return None
    return embedding_model

# AnythingLLM Configuration
ANYTHINGLLM_BASE_URL = "http://localhost:3001"
ANYTHINGLLM_API_KEY = "0X0A2EY-ZVS42WG-JRC88P8-5CBQVA7"

# Headers for AnythingLLM API
def get_headers():
    return {
        "Authorization": f"Bearer {ANYTHINGLLM_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

# Get available workspaces
def get_workspaces():
    try:
        response = requests.get(
            f"{ANYTHINGLLM_BASE_URL}/api/v1/workspaces",
            headers=get_headers()
        )
        response.raise_for_status()
        return response.json().get("workspaces", [])
    except Exception as e:
        print(f"Error fetching workspaces: {e}")
        return []

# OpenAI-compatible /v1/models endpoint
@app.route("/v1/models", methods=["GET"])
def list_models():
    workspaces = get_workspaces()
    
    models = []
    for ws in workspaces:
        model_id = f"anythingllm/{ws['slug']}"
        models.append({
            "id": model_id,
            "object": "model",
            "created": int(datetime.fromisoformat(ws["createdAt"].replace("Z", "+00:00")).timestamp()),
            "owned_by": "anythingllm",
            "permission": [],
            "root": model_id,
            "parent": None,
        })
    
    return jsonify({
        "object": "list",
        "data": models
    })

# OpenAI-compatible /v1/chat/completions endpoint
@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = request.json
        model = data.get("model", "")
        messages = data.get("messages", [])
        stream = data.get("stream", False)
        temperature = data.get("temperature", 0.7)
        max_tokens = data.get("max_tokens", None)
        
        # Extract workspace slug from model name
        # Format: anythingllm/{workspace-slug} or just {workspace-slug}
        workspace_slug = model.replace("anythingllm/", "").strip()
        
        if not workspace_slug:
            # Default to first available workspace
            workspaces = get_workspaces()
            if workspaces:
                workspace_slug = workspaces[0]["slug"]
            else:
                return jsonify({"error": "No workspaces available"}), 400
        
        # Convert messages to AnythingLLM format
        # Get the last user message as the prompt
        user_message = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_message = msg.get("content", "")
                break
        
        if not user_message:
            return jsonify({"error": "No user message found"}), 400
        
        # Call AnythingLLM chat API
        anythingllm_payload = {
            "message": user_message,
            "mode": "chat"
        }
        
        response = requests.post(
            f"{ANYTHINGLLM_BASE_URL}/api/v1/workspace/{workspace_slug}/chat",
            headers=get_headers(),
            json=anythingllm_payload,
            stream=stream
        )
        
        response.raise_for_status()
        
        if stream:
            return handle_streaming_response(response, model)
        else:
            return handle_non_streaming_response(response, model)
            
    except requests.exceptions.RequestException as e:
        print(f"Error calling AnythingLLM API: {e}")
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        print(f"Unexpected error: {e}")
        return jsonify({"error": str(e)}), 500

def handle_non_streaming_response(response, model):
    """Handle non-streaming response from AnythingLLM"""
    try:
        result = response.json()
        text_response = result.get("textResponse", "")
        
        # Convert to OpenAI format
        openai_response = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text_response
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }
        
        return jsonify(openai_response)
    except Exception as e:
        print(f"Error handling non-streaming response: {e}")
        return jsonify({"error": str(e)}), 500

def handle_streaming_response(response, model):
    """Handle streaming response from AnythingLLM"""
    def generate():
        try:
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    
                    # AnythingLLM streams in a specific format
                    # Convert to OpenAI SSE format
                    try:
                        data = json.loads(decoded_line)
                        text_response = data.get("textResponse", "")
                        
                        chunk = {
                            "id": f"chatcmpl-{int(time.time())}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "content": text_response
                                },
                                "finish_reason": None
                            }]
                        }
                        
                        yield f"data: {json.dumps(chunk)}\n\n"
                    except json.JSONDecodeError:
                        # Not JSON, might be raw text
                        chunk = {
                            "id": f"chatcmpl-{int(time.time())}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "content": decoded_line
                                },
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
            
            # Send final chunk
            final_chunk = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            print(f"Error in streaming: {e}")
            error_chunk = {
                "error": {
                    "message": str(e),
                    "type": "server_error"
                }
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
    
    return Response(generate(), content_type='text/event-stream')

# OpenAI-compatible /v1/embeddings endpoint
@app.route("/v1/embeddings", methods=["POST"])
def create_embeddings():
    try:
        data = request.json
        input_data = data.get("input", "")
        model = data.get("model", "text-embedding-ada-002")
        encoding_format = data.get("encoding_format", "float")
        
        # Get embedding model
        embed_model = get_embedding_model()
        if embed_model is None:
            return jsonify({
                "error": {
                    "message": "Embedding model not available. Please install sentence-transformers: pip install sentence-transformers",
                    "type": "server_error"
                }
            }), 500
        
        # Handle both string and list inputs
        if isinstance(input_data, str):
            texts = [input_data]
        elif isinstance(input_data, list):
            texts = input_data
        else:
            return jsonify({"error": "Invalid input format"}), 400
        
        # Generate embeddings
        embeddings = embed_model.encode(texts, normalize_embeddings=True)
        
        # Convert to OpenAI format
        embedding_data = []
        total_tokens = 0
        
        for idx, (text, embedding) in enumerate(zip(texts, embeddings)):
            # Estimate tokens (rough approximation)
            tokens = len(text.split())
            total_tokens += tokens
            
            embedding_data.append({
                "object": "embedding",
                "embedding": embedding.tolist(),
                "index": idx
            })
        
        response = {
            "object": "list",
            "data": embedding_data,
            "model": model,
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Error creating embeddings: {e}")
        return jsonify({"error": str(e)}), 500

# Health check endpoint
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "anythingllm_url": ANYTHINGLLM_BASE_URL})

# Root endpoint
@app.route("/", methods=["GET"])
def root():
    return jsonify({
        "message": "LiteLLM Proxy for AnythingLLM",
        "endpoints": {
            "models": "/v1/models",
            "chat": "/v1/chat/completions",
            "embeddings": "/v1/embeddings",
            "health": "/health"
        }
    })

if __name__ == "__main__":
    print("Starting LiteLLM Proxy for AnythingLLM...")
    print(f"AnythingLLM URL: {ANYTHINGLLM_BASE_URL}")
    print("Proxy will run on http://localhost:8000")
    print("\nAvailable workspaces:")
    workspaces = get_workspaces()
    for ws in workspaces:
        print(f"  - {ws['slug']} (model: anythingllm/{ws['slug']})")
    print("\nStarting server...")
    app.run(host="0.0.0.0", port=8000, debug=True)
