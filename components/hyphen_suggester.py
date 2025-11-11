# components/hyphen_suggester.py

import spacy
from spacy.matcher import Matcher
from collections import defaultdict

nlp = spacy.load("en_core_web_sm")

def detect_hyphen_suggestions(lines):
    matcher = Matcher(nlp.vocab)

    # Pattern: (ADJ|NUM) + NOUN + NOUN → possible compound needing hyphen
    pattern = [
        {"POS": {"IN": ["ADJ", "NUM"]}},
        {"POS": "NOUN"},
        {"POS": "NOUN"}
    ]
    matcher.add("HYPHEN_SUGGESTION", [pattern])

    suggestions = defaultdict(list)

    for i, line in enumerate(lines, start=1):
        doc = nlp(line)
        matches = matcher(doc)

        for match_id, start, end in matches:
            span = doc[start:end]
            suggestion_text = f"{span[0].text}-{span[1].text} {span[2].text}"
            suggestions[line].append({
                "line_number": i,
                "original": span.text,
                "suggestion": suggestion_text
            })

    return suggestions


def report_hyphen_suggestions(suggestions):
    print("\n🛠️ Hyphenation Suggestions (Rule 8.1):\n")
    for line, entries in suggestions.items():
        for entry in entries:
            print(f"🔸 Line {entry['line_number']}: '{entry['original']}'")
            print(f"   💡 Suggestion: Use hyphen → '{entry['suggestion']}'\n")
