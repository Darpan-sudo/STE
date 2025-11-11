import spacy
from spacy.tokens import Token
from spacy.language import Language
import json
import os
import sys
from pathlib import Path
from typing import Dict, List
from difflib import get_close_matches
import pdfplumber

class STEReplacer:
    def __init__(self, json_dir: str = "data", model: str = "en_core_web_trf"):
        self.json_dir = json_dir
        self.pos_replacements = {}
        self.approved_words = set()
        self.all_keys = set()
        self.nlp = None
        self.lemmatizer_nlp = spacy.load("en_core_web_trf", disable=["ner", "parser", "attribute_ruler", "lemmatizer"])

        self.pos_file_mapping = {
            "NOUN": "noun.json",
            "VERB": "verb.json",
            "ADJ": "adj.json",
            "ADV": "adv.json",
            "CCONJ": "conj.json",
            "ADP": "prep.json",
            "X": "other.json",
        }

        self._load_replacements()
        self._setup_nlp(model)

    def _load_replacements(self) -> None:
        for pos_tag, filename in self.pos_file_mapping.items():
            filepath = os.path.join(self.json_dir, filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, "r", encoding="utf-8") as file:
                        data_list = json.load(file)
                        current_replacements = {}

                        for data in data_list:
                            if not isinstance(data, dict):
                                continue
                            word = data.get("word", "").strip()
                            replacement = data.get("meaning_alternatives", "").strip()
                            lower_word = word.lower()
                            self.approved_words.add(lower_word)
                            self.all_keys.add(lower_word)
                            if word.islower() and replacement:
                                current_replacements.setdefault(lower_word, []).append(replacement.lower().strip("'\""))

                        self.pos_replacements[pos_tag] = current_replacements
                        print(f"✅ Loaded {len(current_replacements)} non-STE replacements for {pos_tag}")
                except Exception as e:
                    print(f"❌ Error loading {filepath}: {e}")
            else:
                print(f"⚠️ File not found: {filepath}")

    def _preserve_case(self, original: str, replacement: str) -> str:
        if original.isupper():
            return replacement.upper()
        elif original.istitle():
            return replacement.capitalize()
        return replacement.lower()

    def _spell_correct(self, word: str) -> str:
        word = word.lower().strip()
        matches = get_close_matches(word, self.all_keys, n=1, cutoff=0.7)
        return matches[0] if matches else word

    def _setup_nlp(self, model: str) -> None:
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"⚠️ Model '{model}' not found. Falling back to 'en_core_web_sm'")
            self.nlp = spacy.load("en_core_web_sm")

        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")

        if not Token.has_extension("ste_replacement"):
            Token.set_extension("ste_replacement", default=None, force=True)

        if not Token.has_extension("was_replaced"):
            Token.set_extension("was_replaced", default=False, force=True)

        if "ste_replacer" not in self.nlp.pipe_names:
            @Language.component("ste_replacer")
            def ste_replacer_component(doc):
                for token in doc:
                    pos_tag = token.pos_
                    raw_text = token.text.lower()
                    corrected_text = self._spell_correct(raw_text)

                    if not corrected_text.strip():
                        token._.ste_replacement = token.text
                        token._.was_replaced = False
                        continue

                    temp_doc = self.lemmatizer_nlp(corrected_text)
                    corrected_lemma = temp_doc[0].text.lower()

                    if pos_tag in self.pos_replacements and corrected_lemma in self.pos_replacements[pos_tag]:
                        options = self.pos_replacements[pos_tag][corrected_lemma]
                        joined = "/".join([self._preserve_case(token.text, opt) for opt in options])
                        token._.ste_replacement = joined
                        token._.was_replaced = True
                    else:
                        token._.ste_replacement = token.text
                        token._.was_replaced = False
                return doc

            self.nlp.add_pipe("ste_replacer", last=True)

    def replace_text(self, text: str, show_details: bool = False, highlight: bool = True, join_with_slash: bool = True) -> str:
        doc = self.nlp(text)
        if show_details:
            print("🔍 Token-by-token replacements:")
            for token in doc:
                if token._.was_replaced:
                    print(f"  {token.text} ({token.pos_}) → {token._.ste_replacement}")
        parts = []
        for token in doc:
            replacement = token._.ste_replacement
            if token._.was_replaced and not join_with_slash:
                replacement = replacement.split("/")[0]
            if token._.was_replaced and highlight:
                replacement = f"[{replacement}]"
            parts.append(replacement + token.whitespace_)
        return "".join(parts)

    def detect_and_rewrite_passive_voice(self, sentence: str) -> str:
        doc = self.nlp(sentence)

        for sent in doc.sents:
            subject = None
            agent = None
            main_verb = None
            auxiliaries = []

            for token in sent:
                if token.dep_ in {"nsubjpass", "nsubj:pass"}:
                    subject = token
                elif token.dep_ == "agent":
                    agent = token
                elif token.pos_ == "AUX":
                    auxiliaries.append(token)
                elif token.tag_ == "VBN" and (token.dep_ == "ROOT" or token.head.dep_ == "auxpass"):
                    main_verb = token

            if subject and main_verb:
                # Get the agent (who did the action)
                if agent:
                    agent_text = " ".join(tok.text for tok in agent.subtree if tok.text.lower() != "by")
                else:
                    agent_text = "Someone"

                # Use the correct past tense verb
                verb = main_verb.lemma_
                if main_verb.tag_ == "VBD":
                    verb_text = main_verb.text
                else:
                    if verb.endswith("e"):
                        verb_text = verb + "d"
                    else:
                        verb_text = verb + "ed"

                # Get subject group (e.g. "the item")
                subject_span = " ".join(tok.text for tok in doc if tok == subject or tok.head == subject)

                # Build the rest of the sentence (excluding auxiliaries, subject, main_verb, agent)
                skip = set(auxiliaries + [main_verb, subject])
                if agent:
                    skip.update(agent.subtree)

                rest = " ".join(tok.text for tok in sent if tok not in skip and tok.pos_ != "PUNCT")

                # Final reconstruction
                rewritten = f"{agent_text.capitalize()} {verb_text} {subject_span}"
                if rest:
                    rewritten += " " + rest
                return rewritten.strip()

        return sentence



    def get_replacements(self, text: str) -> List[Dict[str, str]]:
        doc = self.nlp(text)
        return [
            {"original": token.text, "replacement": token._.ste_replacement, "pos": token.pos_}
            for token in doc if token._.was_replaced
        ]

def extract_text_from_file(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext in [".txt", ".adoc"]:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception as e:
            print(f"❌ Error reading PDF: {e}")
            return ""
    else:
        raise ValueError("Unsupported file format. Only .txt, .adoc, .pdf are supported.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="STE Replacer - Identify non-STE words and passive voice.")
    parser.add_argument("file", help="Input file path (.txt, .adoc, or .pdf)")
    parser.add_argument("--json", help="Save replacements as JSON file", action="store_true")
    args = parser.parse_args()

    file_path = args.file
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    input_text = extract_text_from_file(file_path)
    lines = input_text.splitlines()

    ste = STEReplacer(json_dir="data")
    print("🔄 Processing with STE Replacer...\n")

    replacements_found = []
    for line_num, line in enumerate(lines, start=1):
        doc = ste.nlp(line)
        for token in doc:
            if token._.was_replaced:
                replacements_found.append({
                    "line": line_num,
                    "original": token.text,
                    "pos": token.pos_,
                    "replacement": token._.ste_replacement
                })

    if replacements_found:
        print("📝 Words Needing Replacement:\n")
        for item in replacements_found:
            print(f"Line {item['line']:>4}: {item['original']} ({item['pos']}) → {item['replacement']}")
    else:
        print("✅ No replacements needed. All words are STE-compliant.")

    print("\n🔁 Passive Voice Rewrites:\n")
    for line_num, line in enumerate(lines, start=1):
        rewritten = ste.detect_and_rewrite_passive_voice(line)
        if rewritten.strip() != line.strip():
            print(f"Line {line_num}:")
            print(f"   Original : {line.strip()}")
            print(f"   Rewritten: {rewritten.strip()}")

    if args.json:
        with open("replacements_output.json", "w", encoding="utf-8") as f:
            json.dump(replacements_found, f, indent=2)
        print("🧾 Saved replacements to replacements_output.json")
