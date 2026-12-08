"""Local Ollama adapter. Do not return fake JSON when inference fails."""
import os
import requests
from contextvars import ContextVar

_LAST_GENERATION_STATS = ContextVar("last_generation_stats", default=None)

def get_last_generation_stats():
    """Metadata from the most recent Ollama GPT_request in the current context."""
    value = _LAST_GENERATION_STATS.get()
    return dict(value) if value is not None else None


OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_GEN_MODEL = os.environ.get("OLLAMA_GEN_MODEL", "qwen3.5:9b")
OLLAMA_EMB_MODEL = os.environ.get("OLLAMA_EMB_MODEL", "nomic-embed-text")
TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))
NUM_PREDICT = int(os.environ.get("OLLAMA_NUM_PREDICT", "2000"))
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "32768"))

def GPT_request(prompt, prompt_param=None):
    options = {"temperature": TEMPERATURE, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX}
    if isinstance(prompt_param, dict) and "seed" in prompt_param:
        options["seed"] = int(prompt_param["seed"])
    elif os.environ.get("OLLAMA_SEED"):
        options["seed"] = int(os.environ["OLLAMA_SEED"])
    payload = {"model": OLLAMA_GEN_MODEL, "prompt": prompt, "format": "json", "stream": False,
               "think": False, "options": options}
    response = requests.post(f"{OLLAMA_BASE_URL}/api/generate",json=payload,timeout=300)
    response.raise_for_status()
    data = response.json()
    _LAST_GENERATION_STATS.set({
        "model": data.get("model"),
        "done": data.get("done"),
        "done_reason": data.get("done_reason"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
        "eval_duration_ns": data.get("eval_duration"),
        "total_duration_ns": data.get("total_duration"),
        "requested_num_ctx": options["num_ctx"],
        "requested_num_predict": options["num_predict"],
        "prompt_characters": len(prompt),
    })
    result = (data.get("response") or "").strip()
    if not result:
        raise RuntimeError(f"Ollama returned empty response: model={data.get('model')}, "
                           f"done_reason={data.get('done_reason')}, eval_count={data.get('eval_count')}")
    return result

def get_embedding(text,model=OLLAMA_EMB_MODEL):
    response=requests.post(f"{OLLAMA_BASE_URL}/api/embeddings",
                           json={"model":model,"prompt":text.replace("\n"," ")},timeout=300)
    response.raise_for_status()
    return response.json().get("embedding",[])
