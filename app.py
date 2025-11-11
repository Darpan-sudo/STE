import streamlit as st
import os
import spacy
import io
import re
from typing import List, Dict, Any

# Additional imports for file processing
try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Import your existing components (assuming they exist)
try:
    from components.ste_word_checker import STEReplacer, extract_text_from_file
    from components.llm_utills import rewrite_to_active
    from components.post_active_processor import process_active_and_polish
    from components.punctuation import detect_punctuation_violations, report_punctuation_violations
    from components.hyphen_suggester import detect_hyphen_suggestions, report_hyphen_suggestions
    from components.si_unit_checker import check_si_units
    from components.multiword_noun_checker import MultiwordNounChecker
except ImportError:
    st.error("Required components not found. Please ensure all component files are available.")
    st.stop()

# Configure page
st.set_page_config(
    page_title="STE Checker",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'selected_component' not in st.session_state:
    st.session_state.selected_component = None

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF file using multiple methods"""
    text = ""
    
    if not PDF_AVAILABLE:
        raise ImportError("PDF processing requires PyPDF2 and pdfplumber. Install with: pip install PyPDF2 pdfplumber")
    
    # Try pdfplumber first (better for complex layouts)
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        if text.strip():
            return text
    except Exception as e:
        st.warning(f"pdfplumber failed: {e}. Trying PyPDF2...")
    
    # Fallback to PyPDF2
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        raise Exception(f"Both PDF extraction methods failed: {e}")
    
    return text

def extract_text_from_asciidoc(file_content: str) -> str:
    """Extract and convert AsciiDoc content to plain text"""
    content = file_content
    
    # Remove document attributes
    content = re.sub(r'^:[^:]+:.*$', '', content, flags=re.MULTILINE)
    
    # Remove section headers
    content = re.sub(r'^=+\s*(.*?)$', r'\1', content, flags=re.MULTILINE)
    
    # Remove formatting
    content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)
    content = re.sub(r'\*(.*?)\*', r'\1', content)
    content = re.sub(r'__(.*?)__', r'\1', content)
    content = re.sub(r'_(.*?)_', r'\1', content)
    
    # Remove code blocks
    content = re.sub(r'^----.*?----$', '', content, flags=re.MULTILINE | re.DOTALL)
    content = re.sub(r'`(.*?)`', r'\1', content)
    
    # Remove links
    content = re.sub(r'link:[^\[]+\[(.*?)\]', r'\1', content)
    content = re.sub(r'https?://[^\s\[]+\[(.*?)\]', r'\1', content)
    content = re.sub(r'https?://[^\s]+', '', content)
    
    # Remove images
    content = re.sub(r'image:[^\[]+\[(.*?)\]', r'\1', content)
    
    # Remove list markers
    content = re.sub(r'^\*+\s+', '', content, flags=re.MULTILINE)
    content = re.sub(r'^\d+\.\s+', '', content, flags=re.MULTILINE)
    content = re.sub(r'^-\s+', '', content, flags=re.MULTILINE)
    
    # Remove tables
    content = re.sub(r'^\|.*$', '', content, flags=re.MULTILINE)
    
    # Remove comments
    content = re.sub(r'^//.*$', '', content, flags=re.MULTILINE)
    
    # Clean up whitespace
    content = re.sub(r'\n\s*\n\s*\n', '\n\n', content)
    content = re.sub(r'\[.*?\]', '', content)
    content = re.sub(r'<<.*?>>', '', content)
    
    return content.strip()

def extract_text_from_uploaded_file(uploaded_file) -> str:
    """Extract text from uploaded file based on its type"""
    if uploaded_file.type == "text/plain":
        return str(uploaded_file.read(), "utf-8")
    
    elif uploaded_file.type == "application/pdf":
        return extract_text_from_pdf(uploaded_file.read())
    
    elif uploaded_file.name.endswith(('.adoc', '.asciidoc')) or uploaded_file.type == "text/plain":
        content = str(uploaded_file.read(), "utf-8")
        if any(marker in content[:1000] for marker in ['= ', '== ', '=== ', '::', 'image:', 'link:']):
            return extract_text_from_asciidoc(content)
        else:
            return content
    
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.type}")

@st.cache_resource
def load_spacy_model():
    """Load spaCy model with caching"""
    try:
        nlp = spacy.load("en_core_web_sm")
        if "parser" not in nlp.pipe_names and "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp
    except OSError:
        st.error("spaCy model 'en_core_web_sm' not found. Please install it using: python -m spacy download en_core_web_sm")
        st.stop()

def process_file(file_content: str) -> Dict[str, Any]:
    """Process the uploaded file and return all analysis results"""
    
    paragraphs = file_content.split('\n')
    nlp = load_spacy_model()
    
    # STE Replacement
    ste = STEReplacer(json_dir="data")
    ste_flagged = []
    for line_num, line in enumerate(paragraphs, start=1):
        if not line.strip():
            continue
        doc = ste.nlp(line)
        for token in doc:
            if hasattr(token._, 'was_replaced') and token._.was_replaced:
                ste_flagged.append({
                    "line": line_num,
                    "original": token.text,
                    "pos": token.pos_,
                    "replacement": getattr(token._, 'ste_replacement', 'N/A')
                })
    
    # Passive Voice Detection
    passive_results = []
    for line_num, para in enumerate(paragraphs, start=1):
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
                            "line": line_num,
                            "phrase": phrase.strip(),
                            "sentence": sent.text.strip()
                        })
                        break
    
    # Process passive sentences with active rewrites
    processed_passive = []
    for passive_info in passive_results:
        try:
            active = rewrite_to_active(passive_info["sentence"])
            result = process_active_and_polish(active)
            processed_passive.append({
                **passive_info,
                "active_rewrite": active,
                "highlighted_ste": result.get('highlighted_ste', ''),
                "replacements": result.get('replacements', []),
                "final_polished": result.get('final_polished', '')
            })
        except Exception as e:
            processed_passive.append({
                **passive_info,
                "active_rewrite": f"Error processing: {str(e)}",
                "highlighted_ste": "",
                "replacements": [],
                "final_polished": ""
            })
    
    # Other checks
    punctuation_violations = detect_punctuation_violations(paragraphs)
    hyphen_suggestions = detect_hyphen_suggestions(paragraphs)
    si_results = check_si_units(paragraphs)
    
    # Multi-word noun check
    mwn_checker = MultiwordNounChecker()
    mwn_results = mwn_checker.process(paragraphs)
    
    return {
        "paragraphs": paragraphs,
        "ste_flagged": ste_flagged,
        "passive_results": processed_passive,
        "punctuation_violations": punctuation_violations,
        "hyphen_suggestions": hyphen_suggestions,
        "si_results": si_results,
        "mwn_results": mwn_results
    }

def display_original_document(paragraphs: List[str]):
    """Display the original document with line numbers"""
    st.header("📄 Original Document")
    
    for i, paragraph in enumerate(paragraphs, start=1):
        if paragraph.strip():
            st.text(f"{i:3d}: {paragraph}")
        else:
            st.text(f"{i:3d}:")

def display_ste_replacements(ste_flagged: List[Dict]):
    """Display STE word replacements"""
    st.subheader("📝 STE Word Replacements")
    
    if not ste_flagged:
        st.success("✅ All good! No STE replacements needed.")
        return
    
    for entry in ste_flagged:
        with st.container():
            col1, col2, col3 = st.columns([1, 2, 2])
            with col1:
                st.write(f"**Line {entry['line']}:**")
            with col2:
                st.write(f"❌ {entry['original']} ({entry['pos']})")
            with col3:
                st.write(f"✅ {entry['replacement']}")

def display_passive_voice(passive_results: List[Dict]):
    """Display passive voice sentences and their active rewrites"""
    st.subheader("⚠️ Passive Voice Detection & Active Rewrites")
    
    if not passive_results:
        st.success("✅ No passive voice detected.")
        return
    
    for i, info in enumerate(passive_results, 1):
        with st.expander(f"Passive Sentence {i} (Line {info['line']})"):
            st.write("**Original Passive Sentence:**")
            st.info(info["sentence"])
            
            st.write("**Passive Phrase:**")
            st.code(info["phrase"])
            
            st.write("**Active Rewrite:**")
            st.success(info["active_rewrite"])
            
            if info.get("highlighted_ste"):
                st.write("**Highlighted STE Issues:**")
                st.warning(info["highlighted_ste"])
            
            if info.get("replacements"):
                st.write("**STE Replacements:**")
                for repl in info["replacements"]:
                    st.write(f"• {repl}")
            
            if info.get("final_polished"):
                st.write("**Final Polished Version:**")
                st.success(info["final_polished"])

def display_punctuation_violations(punctuation_violations: List[Dict]):
    """Display punctuation violations"""
    st.subheader("⚠️ Punctuation Violations")
    
    if not punctuation_violations:
        st.success("✅ No punctuation violations found.")
        return
    
    for violation in punctuation_violations:
        st.error(f"Line {violation.get('line', 'N/A')}: {violation.get('message', 'Unknown violation')}")

def display_hyphen_suggestions(hyphen_suggestions: List[Dict]):
    """Display hyphen suggestions"""
    st.subheader("🔗 Hyphen Suggestions")
    
    if not hyphen_suggestions:
        st.success("✅ No hyphen suggestions.")
        return
    
    for suggestion in hyphen_suggestions:
        st.warning(f"Line {suggestion.get('line', 'N/A')}: {suggestion.get('suggestion', 'Unknown suggestion')}")

def display_si_units(si_results: List[Dict]):
    """Display SI unit compliance check"""
    st.subheader("🔎 SI Unit Compliance Check")
    
    if not si_results:
        st.success("✅ All units use proper SI formatting.")
        return
    
    for entry in si_results:
        with st.expander(f"Line {entry['line']}: {entry['text'][:50]}..."):
            for issue in entry['issues']:
                st.warning(f"⚠️ {issue}")

def display_multiword_nouns(mwn_results: Any):
    """Display multi-word noun check results"""
    st.subheader("📏 Multi-Word Noun Rule Check (Rule 2.1 & 2.2)")
    
    if not mwn_results:
        st.success("✅ No multi-word noun issues found.")
        return
    
    st.info("Multi-word noun results would be displayed here based on your checker's output format.")

def main():
    st.title("📝 STE Checker")
    st.markdown("Upload a document to check for STE compliance, passive voice, punctuation, and more!")
    
    # Show supported file types and requirements
    with st.expander("ℹ️ Supported File Types & Requirements"):
        st.markdown("""
        **Supported formats:**
        - ✅ **Text files** (.txt) - Always supported
        - 📄 **PDF files** (.pdf) - Requires: `pip install PyPDF2 pdfplumber`
        - 📋 **AsciiDoc files** (.adoc, .asciidoc) - Built-in support
        
        **Installation for PDF support:**
        ```bash
        pip install PyPDF2 pdfplumber
        ```
        """)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['txt', 'pdf', 'adoc', 'asciidoc'],
        help="Upload a text file, PDF, or AsciiDoc file for analysis"
    )
    
    if uploaded_file is not None:
        # Read file content based on type
        try:
            content = extract_text_from_uploaded_file(uploaded_file)
            
            # Show file info
            st.info(f"📄 File: {uploaded_file.name} ({uploaded_file.type})")
            
            # Show preview of content
            with st.expander("📖 Preview extracted content (first 500 characters)"):
                st.text(content[:500] + "..." if len(content) > 500 else content)
            
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            
            # Show installation instructions if needed
            if "PyPDF2" in str(e) or "pdfplumber" in str(e):
                st.code("pip install PyPDF2 pdfplumber")
            
            return
        
        # Process the file
        if st.button("🚀 Analyze Document", type="primary"):
            with st.spinner("Analyzing document..."):
                try:
                    st.session_state.processed_data = process_file(content)
                    st.success("Analysis complete!")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
                    return
    
    # Display results if available
    if st.session_state.processed_data:
        data = st.session_state.processed_data
        
        # Create two columns
        col1, col2 = st.columns([1, 1])
        
        with col1:
            display_original_document(data["paragraphs"])
        
        with col2:
            st.header("🛠️ Analysis Results")
            
            # Create buttons for each component
            components = [
                ("STE Replacements", "ste", len(data["ste_flagged"])),
                ("Passive Voice", "passive", len(data["passive_results"])),
                ("Punctuation", "punctuation", len(data["punctuation_violations"])),
                ("Hyphen Suggestions", "hyphen", len(data["hyphen_suggestions"])),
                ("SI Units", "si", len(data["si_results"])),
                ("Multi-Word Nouns", "mwn", 1 if data["mwn_results"] else 0)
            ]
            
            # Create button grid
            button_cols = st.columns(3)
            for i, (name, key, count) in enumerate(components):
                with button_cols[i % 3]:
                    badge = f"({count})" if count > 0 else ""
                    if st.button(f"{name} {badge}", key=f"btn_{key}", use_container_width=True):
                        st.session_state.selected_component = key
            
            # Display selected component
            st.markdown("---")
            
            if st.session_state.selected_component == "ste":
                display_ste_replacements(data["ste_flagged"])
            elif st.session_state.selected_component == "passive":
                display_passive_voice(data["passive_results"])
            elif st.session_state.selected_component == "punctuation":
                display_punctuation_violations(data["punctuation_violations"])
            elif st.session_state.selected_component == "hyphen":
                display_hyphen_suggestions(data["hyphen_suggestions"])
            elif st.session_state.selected_component == "si":
                display_si_units(data["si_results"])
            elif st.session_state.selected_component == "mwn":
                display_multiword_nouns(data["mwn_results"])
            else:
                st.info("👆 Click on any button above to view specific analysis results.")

if __name__ == "__main__":
    main()