import os
import sys
import argparse
import spacy

from components.ste_word_checker import STEReplacer, extract_text_from_file
from components.passive_checker import passive_voice_component


nlp = spacy.load("en_core_web_trf")

# Add sentencizer for sentence splitting if not already in the pipeline
if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")

# Register the passive voice component
if "passive_voice_component" not in nlp.pipe_names:
    nlp.add_pipe("passive_voice_component", last=True)


def run_ste_module(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    print(f"📄 Reading: {file_path}")
    input_text = extract_text_from_file(file_path)
    lines = input_text.splitlines()

    ste = STEReplacer(json_dir="data")
    print("🔍 Running STE Replacement Check...\n")

    flagged = []

    for line_num, line in enumerate(lines, start=1):
        doc = ste.nlp(line)
        for token in doc:
            if token._.was_replaced:
                flagged.append({
                    "line": line_num,
                    "original": token.text,
                    "pos": token.pos_,
                    "replacement": token._.ste_replacement
                })

    # Passive voice check on full input
    full_doc = nlp(input_text)
    passive_sentences = full_doc._.passive_sentences

    return flagged, passive_sentences


def main():
    parser = argparse.ArgumentParser(description="STE Checker Main Runner")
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
        for idx, sentence in enumerate(passive_sentences, 1):
            print(f"{idx:>2}. {sentence}")
    else:
        print("✅ No passive voice detected.")


if __name__ == "__main__":
    main()
