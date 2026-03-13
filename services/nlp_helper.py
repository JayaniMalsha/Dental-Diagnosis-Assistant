# services/nlp_helper.py
import spacy
from spacy.lang.en.stop_words import STOP_WORDS
from dental_symptoms import DENTAL_SYMPTOMS

# Load English model once
nlp = spacy.load("en_core_web_sm")

def extract_symptom_keywords(text, top_n=5):
    """
    Extract relevant dental symptom keywords from input text.
    
    Args:
        text (str): Patient's input text.
        top_n (int): Maximum number of keywords to return.
    
    Returns:
        List[str]: Filtered dental symptom keywords.
    """
    doc = nlp(text.lower())
    
    # Keep nouns, adjectives, and verbs, ignoring stop words
    candidate_tokens = [
        token.text for token in doc
        if token.pos_ in ["NOUN", "ADJ", "VERB"] and token.text not in STOP_WORDS
    ]
    
    # Match tokens against dental symptoms dictionary
    filtered = []
    for token in candidate_tokens:
        for symptom in DENTAL_SYMPTOMS:
            if symptom in token:
                filtered.append(symptom)
    
    # Remove duplicates while preserving order
    seen = set()
    keywords = []
    for word in filtered:
        if word not in seen:
            keywords.append(word)
            seen.add(word)
    
    return keywords[:top_n]