# components/passive_checker.py
import spacy
from spacy.tokens import Doc

# ✅ Register the extension attribute ONCE
if not Doc.has_extension("passive_sentences"):
    Doc.set_extension("passive_sentences", default=[])

@spacy.Language.component("passive_voice_component")
def passive_voice_component(doc):
    passive_sentences = []
    for sent in doc.sents:
        if any(
            token.dep_ == "auxpass"
            or (token.dep_ == "nsubj:pass" and token.head.tag_ == "VBN")
            or (
                token.tag_ == "VBN"
                and any(
                    aux.dep_ == "aux"
                    and aux.text.lower() in {
                        "is", "was", "were", "been", "being", "be",
                        "are", "am", "may", "might", "must", "should",
                        "could", "would", "can", "shall", "will"
                    }
                    for aux in token.children
                )
            )
            for token in sent
        ):
            passive_sentences.append(sent.text.strip())
    doc._.passive_sentences = passive_sentences
    return doc
