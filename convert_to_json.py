import re
import json

data = {"ste_dictionary": []}
entry = {}

with open("rules.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line.startswith("- word:"):
            if entry:
                data["ste_dictionary"].append(entry)
            entry = {"word": line.split(":")[1].strip()}
        elif ": " in line:
            key, val = line.split(": ", 1)
            entry[key.strip()] = val.strip()
        elif line.startswith("  ") or line.startswith("|"):
            # Multiline handling if needed
            pass

# Add last entry
if entry:
    data["ste_dictionary"].append(entry)

with open("rules.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
