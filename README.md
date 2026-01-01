# AnythingLLM LiteLLM Proxy

OpenAI-compatible API wrapper for AnythingLLM that works with Continue.dev

## Setup

1. Install Python dependencies:
```powershell
pip install -r requirements.txt
```

2. Start the proxy server:
```powershell
python app.py
```

The proxy will run on `http://localhost:8000`

## Configuration

### For Continue.dev

Add this configuration to your Continue.dev config file (`.continue/config.json`):

```json
{
  "models": [
    {
      "title": "AnythingLLM Azure",
      "provider": "openai",
      "model": "anythingllm/azure",
      "apiBase": "http://localhost:8000/v1",
      "apiKey": "dummy-key"
    }
  ]
}
```

**Note:** The `apiKey` can be any value since authentication is handled by the proxy.

## Available Models

The proxy automatically discovers workspaces from your AnythingLLM instance. Each workspace becomes a model:

- Format: `anythingllm/{workspace-slug}`
- Example: `anythingllm/azure`

To see all available models, visit: `http://localhost:8000/v1/models`

## API Endpoints

- `GET /v1/models` - List available models (workspaces)
- `POST /v1/chat/completions` - OpenAI-compatible chat endpoint
- `POST /v1/embeddings` - OpenAI-compatible embeddings endpoint
- `GET /health` - Health check

## How It Works

1. The proxy translates OpenAI API format to AnythingLLM's chat API
2. Workspace slugs are used as model identifiers
3. Messages are converted to AnythingLLM's expected format
4. Responses are converted back to OpenAI format

## Testing

Test the proxy with curl:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/v1/chat/completions" `
  -Method Post `
  -Headers @{"Content-Type"="application/json"} `
  -Body (@{
    model = "anythingllm/azure"
    messages = @(
      @{
        role = "user"
        content = "Hello, how are you?"
      }
    )
  } | ConvertTo-Json)
```

## Embeddings

The proxy includes embedding support using the `sentence-transformers` library with the `all-MiniLM-L6-v2` model. This provides 384-dimensional embeddings compatible with the OpenAI embeddings API.

### Testing Embeddings

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/v1/embeddings" `
  -Method Post `
  -Headers @{"Content-Type"="application/json"} `
  -Body (@{
    model = "text-embedding-ada-002"
    input = "Hello world"
  } | ConvertTo-Json)
```

## Current Configuration

- AnythingLLM URL: `http://localhost:3001`
- Discovered Workspace: `azure`
- Model for Continue.dev: `anythingllm/azure`
- Embedding Model: `all-MiniLM-L6-v2` (384 dimensions)
