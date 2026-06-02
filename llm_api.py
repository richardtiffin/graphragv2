from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama
from loguru import logger
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Local OpenHermes API")

# ----- Model paths -----
model_path = "/home/rich/models/openhermes-2.5-mistral-7b.Q4_K_M.gguf"

logger.info(f"Loading chat model from {model_path}...")
chat_llm = Llama(
    model_path=model_path,
    n_ctx=4096,
    n_gpu_layers=20
)
logger.info("Chat model loaded successfully!")

logger.info(f"Loading embedding model from {model_path}...")
embed_llm = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device="cuda"
)
logger.info("Embedding model loaded successfully!")

# ----- Chat endpoint -----
class ChatRequest(BaseModel):
    messages: list
    max_tokens: int = 256
    temperature: float = 0.7

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    prompt = "\n".join([m["content"] for m in req.messages])
    logger.info(f"Received prompt: {prompt[:100]}...")  # log first 100 chars
    response = chat_llm(prompt, max_tokens=req.max_tokens, temperature=req.temperature)
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response["choices"][0]["text"]},
            "finish_reason": "stop"
        }]
    }

# ----- Embeddings endpoint -----
class EmbeddingRequest(BaseModel):
    input: str
    model: str = "embedding-model"

@app.post("/v1/embeddings")
def embedding(req: EmbeddingRequest):
    emb = embed_llm.encode(req.input, normalize_embeddings=True).tolist()
    return {
        "data": [{"embedding": emb, "index": 0}],
        "model": req.model,
        "object": "list"
    }

# ----- Root endpoint -----
@app.get("/")
def root():
    return {"status": "Local OpenHermes API running"}
