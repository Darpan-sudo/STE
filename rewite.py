import os
import sys
import argparse
import spacy

from components.ste_word_checker import STEReplacer, extract_text_from_file
from components.llm_utills import rewrite_to_active
from components.post_active_processor import process_active_and_polish
from components.punctuation import detect_punctuation_violations, report_punctuation_violations
from components.hyphen_suggester import detect_hyphen_suggestions, report_hyphen_suggestions
from components.si_unit_checker import check_si_units
from components.multiword_noun_checker import MultiwordNounChecker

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

    # --- Punctuation Violation Detection ---
    punctuation_violations = detect_punctuation_violations(paragraphs)

    # --- Hyphen Suggestions ---
    hyphen_suggestions = detect_hyphen_suggestions(paragraphs)

    return flagged, passive_results, punctuation_violations, hyphen_suggestions, paragraphs

def process_passive_sentences(passive_results):
    print("\n⚠️ Passive Voice Sentences & Rewrites:\n")
    for i, info in enumerate(passive_results, 1):
        passive = info["sentence"]
        print(f"{i}. Passive phrase: '{info['phrase']}'")
        print(f"   Passive sentence: {passive}")

        # Convert to active voice
        active = rewrite_to_active(passive)
        print(f"   🔁 Rewritten Active: {active}")

        # Run STE checker on active sentence
        result = process_active_and_polish(active)

        print(f"   🟡 Highlighted: {result['highlighted_ste']}")
        print(f"   🛠️ Replacements: {result['replacements']}")
        print(f"   ✨ Final Polished: {result['final_polished']}\n")

def main():
    parser = argparse.ArgumentParser(description="STE Checker with Passive-to-Active Rewriting, Punctuation, Hyphen, SI Units, and MWN Detection")
    parser.add_argument("file", help="Path to input file (.txt, .pdf, .adoc)")
    args = parser.parse_args()

    replacements, passive_sentences, punctuation_violations, hyphen_suggestions, paragraphs = run_ste_module(args.file)

    if replacements:
        print("\n📝 Words Needing Replacement:\n")
        for entry in replacements:
            print(f"Line {entry['line']:>4}: {entry['original']} ({entry['pos']}) → {entry['replacement']}")
    else:
        print("✅ All good! No STE replacements needed.")

    if passive_sentences:
        process_passive_sentences(passive_sentences)
    else:
        print("✅ No passive voice detected.")

    report_punctuation_violations(punctuation_violations)
    report_hyphen_suggestions(hyphen_suggestions)

    print("\n🔎 SI Unit Compliance Check:\n")
    si_results = check_si_units(paragraphs)
    if si_results:
        for entry in si_results:
            print(f"Line {entry['line']}: {entry['text']}")
            for issue in entry['issues']:
                print(f"   ⚠️ {issue}")
    else:
        print("✅ All units use proper SI formatting.")

    print("\n📏 Multi-Word Noun Rule Check (Rule 2.1 & 2.2):")
    mwn_checker = MultiwordNounChecker()
    mwn_checker.process(paragraphs)
    mwn_checker.report()

if __name__ == "__main__":
    main()
