from components.llm_utills import _send_prompt_to_ollama
from components.ste_wrapper import get_ste_replacements, highlight_ste_replacements

def process_active_and_polish(active_sentence: str) -> dict:
    """
    Processes an active sentence:
    1. Checks for STE violations.
    2. If STE-compliant, returns as-is.
    3. Else applies STE replacements, sends to LLM for polishing.
    """
    # Step 1: Check if sentence is already STE-compliant
    replacements = get_ste_replacements(active_sentence)
    
    if not replacements:
        return {
            "original_active": active_sentence,
            "highlighted_ste": active_sentence,
            "replacements": [],
            "final_polished": active_sentence,
            "status": "✅ Already STE-compliant"
        }

    # Step 2: Highlight violations
    highlighted = highlight_ste_replacements(active_sentence)

    # Step 3: Send revised sentence to LLM for better phrasing
    prompt = (
        f"Improve the clarity and structure of this sentence. "
        f"Keep it in active voice and use STE-compliant, simple English.Only give corrected sentence:\n\n{highlighted}"
    )
    polished = _send_prompt_to_ollama(prompt, model="llama3-custom:latest")

    return {
        "original_active": active_sentence,
        "highlighted_ste": highlighted,
        "replacements": replacements,
        "final_polished": polished,
        "status": "🔄 Rewritten for STE compliance"
    }
