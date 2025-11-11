import re

# Define common non-SI units and their SI alternatives
NON_SI_UNITS = {
    "inch": "millimeter (mm)",
    "inches": "millimeters (mm)",
    "in.": "mm",  # Using "in." instead of "in" to avoid false positives
    "foot": "meter (m)",
    "feet": "meters (m)",
    "ft": "m",
    "pound": "kilogram (kg)",
    "lbs": "kg",
    "psi": "bar",
    "fahrenheit": "celsius",
    "°F": "°C",
}

# Regex patterns for specific unit formats
NUMERIC_WITH_UNITS = r"\b(\d+(?:\.\d+)?)\s*(mm|cm|km|kg|g|mg|in\.|ft|lbs|psi|°F)\b"
INCH_SPECIFIC = r"\b(\d+(?:\.\d+)?)\s*(?:inch(?:es)?|in\.)\b"

# Combined regex to catch non-SI usage or incorrect spacing (like 50mm instead of 50 mm)
UNIT_REGEX = re.compile(f"{NUMERIC_WITH_UNITS}|{INCH_SPECIFIC}", re.IGNORECASE)

def check_si_units(lines):
    results = []
    for i, line in enumerate(lines, start=1):
        findings = []

        # Find improperly spaced units and non-SI units
        for match in UNIT_REGEX.finditer(line):
            groups = match.groups()
            number = groups[0]  # First group is always the number
            unit = next(g for g in groups[1:] if g)  # Get the first non-None group after number
            
            # Handle inches specifically
            if unit.lower() in ['inch', 'inches', 'in.']:
                findings.append(f"'{match.group()}' uses inches. Use millimeters (mm) instead")
                continue

            if unit.lower() in NON_SI_UNITS:
                findings.append(f"'{unit}' is a non-SI unit. Use {NON_SI_UNITS[unit.lower()]}")
            elif f"{number}{unit}" == match.group():
                findings.append(f"Add space between number and unit: '{match.group()}' → '{number} {unit}'")

        # Detect plain non-SI units in text (without numbers)
        for unit, alt in NON_SI_UNITS.items():
            # Skip checking 'in.' in plain text to avoid false positives with preposition 'in'
            if unit == 'in.':
                continue
            if re.search(rf"\b{re.escape(unit)}\b", line, re.IGNORECASE):
                findings.append(f"'{unit}' is a non-SI unit. Use {alt}")

        if findings:
            results.append({
                "line": i,
                "text": line.strip(),
                "issues": list(set(findings))  # Remove any duplicate findings
            })

    return results
