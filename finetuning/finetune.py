import spacy
from spacy.tokens import Token
from spacy.language import Language
import json

# 1. Load STE replacements from JSON
ste_replacements = {}
with open("ste_alternatives_finetune.json", "r", encoding="utf-8") as file:
    for line in file:
        data = json.loads(line.strip())
        original_word = data["prompt"].split("'")[1].lower()
        replacement = data["completion"].lower()
        if original_word not in ste_replacements:
            ste_replacements[original_word] = replacement

# 2. Register the custom component
@Language.component("ste_replacer")  # <-- This decorator registers the component
def ste_replacer(doc):
    for token in doc:
        original = token.text.lower()
        if original in ste_replacements:
            token._.ste_replacement = ste_replacements[original]
        else:
            token._.ste_replacement = token.text
    return doc

# 3. Set up spaCy pipeline
nlp = spacy.load("en_core_web_trf")  # or `spacy.blank("en")`
Token.set_extension("ste_replacement", default=None)

# Add the registered component to the pipeline
nlp.add_pipe("ste_replacer", last=True)  # Now spaCy recognizes "ste_replacer"

# 4. Test
text = "The abnormal condition must be corrected immediately."
doc = nlp(text)

# Print results
for token in doc:
    print(f"Original: {token.text} → STE: {token._.ste_replacement}")

# Full STE-replaced text
ste_text = " ".join([token._.ste_replacement for token in doc])
print("\nFinal STE Text:", ste_text)