import spacy
from spacy.matcher import Matcher
from collections import defaultdict

class MultiwordNounChecker:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.matcher = Matcher(self.nlp.vocab)
        self.mwn_occurrences = defaultdict(list)
        self.results = []

        # Define a pattern to match long MWNs (4+ words)
        pattern = [
            {"POS": {"IN": ["ADJ", "NOUN"]}},
            {"POS": {"IN": ["ADJ", "NOUN"]}},
            {"POS": {"IN": ["ADJ", "NOUN"]}},
            {"POS": {"IN": ["ADJ", "NOUN"]}},
            {"POS": "NOUN", "OP": "*"}
        ]
        self.matcher.add("LONG_MWN", [pattern])

    def process(self, lines):
        for line_number, text in enumerate(lines, start=1):
            doc = self.nlp(text)
            matches = self.matcher(doc)

            for _, start, end in matches:
                span = doc[start:end]
                if len(span) >= 4:
                    mwn_text = span.text.lower()
                    self.mwn_occurrences[mwn_text].append((line_number, span.text))

    def report(self):
        output = []

        output.append("🔍 **MWN Violations & Usage Suggestions:**\n")

        for mwn, instances in self.mwn_occurrences.items():
            if len(mwn.split()) < 4:
                continue  # Skip valid MWNs

            if len(instances) == 1:
                line_num, original = instances[0]
                output.append(f"✅ **'{mwn}'** is acceptable (only once on line {line_num})\n")
            else:
                output.append(f"⚠️ **MWN:** '{mwn}' (appears {len(instances)} times)")
                for idx, (line_num, original_text) in enumerate(instances, start=1):
                    output.append(f"&nbsp;&nbsp;&nbsp;&nbsp;- Instance {idx} on line {line_num}: _\"{original_text}\"_")
                output.append("")

        output.append("📘 **Final Suggestions to resolve long multi-word nouns:**\n")
        output.append("🔹 Use **prepositions** to split the noun group.")
        output.append("   ✏️ Example:")
        output.append("      ❌ _Runway light connection resistance calibration_")
        output.append("      ✅ _Calibration of the resistance of the runway light connection_")
        output.append("🔹 After the first full occurrence, use a shorter or approved form.")
        output.append("🔹 Use **hyphens (-)** to form compound nouns when appropriate.")
        output.append("   ✏️ Example:")
        output.append("      ✅ _cutoff-switch power connection_ (3 words)")

        return output
