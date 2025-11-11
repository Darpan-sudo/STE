from pathlib import Path
import pdfplumber

def extract_text_from_file(file_path,file_type: str) -> str:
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
        raise ValueError("Unsupported file format.")
