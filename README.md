pip install -r requirements.txt

python app.py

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
## Embeddings

The proxy includes embedding support using the `sentence-transformers` library with the `all-MiniLM-L6-v2` model. This provides 384-dimensional embeddings compatible with the OpenAI embeddings API.


## Current Configuration

- AnythingLLM URL: `http://localhost:3001`
- Discovered Workspace: `azure`
- Model for Continue.dev: `anythingllm/azure`
- Embedding Model: `all-MiniLM-L6-v2` (384 dimensions)
