import json

# Load the JSON dictionary
with open("rules.json", "r", encoding="utf-8") as f:
    data = json.load(f)

entries = data.get("ste_dictionary", [])

# Output groups
adverbs = []
conjunctions = []
prepositions = []
nouns = []
verbs = []
adjectives = []
others = []

# Categorize entries by part_of_speech
for entry in entries:
    if not isinstance(entry, dict):
        continue

    raw_pos = entry.get("part_of_speech", "")
    pos = raw_pos.strip().lower().strip("'\"")  # remove quotes like 'v' or "adj"

    if pos.startswith("adv"):
        adverbs.append(entry)
    elif pos.startswith("conj"):
        conjunctions.append(entry)
    elif pos.startswith("prep"):
        prepositions.append(entry)
    elif pos.startswith("n"):
        nouns.append(entry)
    elif pos.startswith("v"):
        verbs.append(entry)
    elif pos.startswith("adj"):
        adjectives.append(entry)
    else:
        others.append(entry)

# Save categorized files
categories = {
    "adv.json": adverbs,
    "conj.json": conjunctions,
    "prep.json": prepositions,
    "noun.json": nouns,
    "verb.json": verbs,
    "adj.json": adjectives,
    "other.json": others
}

for filename, content in categories.items():
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)
    print(f"✅ {filename} — {len(content)} entries")

