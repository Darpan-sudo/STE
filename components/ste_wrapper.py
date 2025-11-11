from components.ste_word_checker import STEReplacer

# Load once globally
ste_replacer = STEReplacer(json_dir="data")

def highlight_ste_replacements(text: str) -> str:
    """Return the text with STE violations highlighted (e.g., wrapped in [brackets])"""
    return ste_replacer.replace_text(text, show_details=False, highlight=True)

def get_ste_replacements(text: str):
    """Return a list of words that need replacement and their suggestions"""
    return ste_replacer.get_replacements(text)
