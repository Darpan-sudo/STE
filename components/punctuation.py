# components/punctuation_checker.py

from typing import List, Dict

DISALLOWED_PUNCTUATION = [';']

def detect_punctuation_violations(lines: List[str]) -> List[Dict]:
    """
    Detects disallowed punctuation in the input lines.
    Currently flags semicolons (;).
    """
    violations = []

    for i, line in enumerate(lines, start=1):
        for symbol in DISALLOWED_PUNCTUATION:
            if symbol in line:
                violations.append({
                    "line_number": i,
                    "punctuation": symbol,
                    "text": line.strip()
                })

    return violations


def report_punctuation_violations(violations: List[Dict]):
    if not violations:
        print("\n✅ No punctuation violations found.")
        return

    print("\n🚫 Punctuation Violations Detected (Section 8):\n")
    for item in violations:
        print(f"🔸 Line {item['line_number']}: contains '{item['punctuation']}'")
        print(f"   ⚠️  Offending text: {item['text']}")
        print(f"   💡 Suggestion: Avoid using '{item['punctuation']}' — rewrite the sentence using a period or conjunction.\n")
