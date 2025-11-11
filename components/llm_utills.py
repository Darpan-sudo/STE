import requests

def rewrite_to_active(sentence: str, model: str = "llama3.1:8b") -> str:
    prompt = f"Rewrite the following sentence in active voice. Only written the rewritten sentence:\n\n{sentence}"
    return _send_prompt_to_ollama(prompt, model)

def _send_prompt_to_ollama(prompt: str, model: str) -> str:
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False}
        )
        if response.status_code == 200:
            return response.json()["response"].strip()
        else:
            print(f"⚠️ Ollama returned {response.status_code}")
            return prompt
    except Exception as e:
        print(f"❌ Error talking to Ollama: {e}")
        return prompt
