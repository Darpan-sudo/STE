import os
import sys
import argparse
import spacy

from components.ste_word_checker import STEReplacer, extract_text_from_file

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Ensure sentence segmentation
if "parser" not in nlp.pipe_names and "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")

def run_ste_module(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    input_text = extract_text_from_file(file_path)
    paragraphs = input_text.split('\n')

    # --- STE Replacement ---
    ste = STEReplacer(json_dir="data")
    flagged = []
    for line_num, line in enumerate(paragraphs, start=1):
        doc = ste.nlp(line)
        for token in doc:
            if token._.was_replaced:
                flagged.append({
                    "line": line_num,
                    "original": token.text,
                    "pos": token.pos_,
                    "replacement": token._.ste_replacement
                })

    # --- Passive Voice Detection ---
    passive_results = []
    for para in paragraphs:
        if not para.strip():
            continue
        doc = nlp(para)
        for sent in doc.sents:
            for token in sent:
                if token.tag_ == "VBN":
                    auxiliaries = [child.text for child in token.children if child.dep_ in ("aux", "auxpass")]
                    if auxiliaries:
                        phrase = " ".join(auxiliaries + [token.text])
                        passive_results.append({
                            "phrase": phrase.strip(),
                            "sentence": sent.text.strip()
                        })
                        break

    return flagged, passive_results

def main():
    parser = argparse.ArgumentParser(description="STE Checker")
    parser.add_argument("file", help="Path to input file (.txt, .pdf, .adoc)")
    args = parser.parse_args()

    replacements, passive_sentences = run_ste_module(args.file)

    if replacements:
        print("\n📝 Words Needing Replacement:\n")
        for entry in replacements:
            print(f"Line {entry['line']:>4}: {entry['original']} ({entry['pos']}) → {entry['replacement']}")
    else:
        print("✅ All good! No STE replacements needed.")

    if passive_sentences:
        print("\n⚠️ Passive Voice Sentences:\n")
        for i, info in enumerate(passive_sentences, 1):
            print(f"{i}. Passive phrase: '{info['phrase']}'")
            print(f"   Sentence: {info['sentence']}\n")
    else:
        print("✅ No passive voice detected.")

if __name__ == "__main__":
    main()
