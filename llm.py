import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1:8b"  # or another model like "mistral", "gemma", etc.


def call_ollama(prompt: str, system_prompt: str = "") -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    if system_prompt:
        payload["system"] = system_prompt

    response = requests.post(OLLAMA_URL, json=payload)
    if response.status_code == 200:
        return response.json()["response"].strip()
    else:
        raise RuntimeError(f"❌ LLM Error: {response.status_code} - {response.text}")


def passive_to_active(sentence: str) -> str:
    prompt = f"Convert the following sentence from passive to active voice:\n\n\"{sentence}\""
    return call_ollama(prompt)


def ste_rewrite(sentence: str) -> str:
    prompt = (
        f"Rewrite the following sentence in Simplified Technical English (STE) "
        f"using only approved vocabulary, and make the sentence as clear and direct as possible:\n\n"
        f"\"{sentence}\""
    )
    return call_ollama(prompt)


def process_line(line: str, line_num: int) -> None:
    if not line.strip():
        return

    print(f"\nLine {line_num:>4}:")
    print(f"   Original : {line.strip()}")

    try:
        active = passive_to_active(line)
        print(f"   Active   : {active}")
        ste_version = ste_rewrite(active)
        print(f"   STE      : {ste_version}")
    except Exception as e:
        print(f"   ⚠️ Error: {e}")


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Rewrite passive sentences into active and STE form using LLM")
    parser.add_argument("file", help="Input .txt file to process")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"❌ File not found: {args.file}")
        exit(1)

    with open(args.file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print("\n🔁 Passive → Active → STE Rewrite\n")

    for i, line in enumerate(lines, start=1):
        process_line(line, i)
