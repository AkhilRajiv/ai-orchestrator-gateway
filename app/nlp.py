import re
import numpy as np
from sentence_transformers import SentenceTransformer

# --- 1. PII Redaction Engine ---

def mask_pii(text: str) -> str:
    """
    Scans the prompt and hard-masks sensitive data to prevent API leakage.
    """
    # Mask Emails
    text = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '[REDACTED_EMAIL]', text)
    
    # Mask Phone Numbers (Basic 10-14 digit matcher)
    text = re.sub(r'\+?\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', '[REDACTED_PHONE]', text)
    
    # Mask Credit Cards (13-16 digits)
    text = re.sub(r'\b(?:\d[ -]*?){13,16}\b', '[REDACTED_CARD]', text)
    
    return text

# --- 2. Semantic Intent Classifier ---

class IntentClassifier:
    def __init__(self):
        # all-MiniLM-L6-v2 is ultra-fast and tiny (~90MB)
        # The first time this runs, it will download the model to your cache.
        self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        
        # Define our enterprise categories and their risk profiles
        self.categories = {
            "financial_policy": {
                "risk": "HIGH", 
                "keywords": "refund cancel charge money policy legal terms credit card delayed order"
            },
            "technical_support": {
                "risk": "LOW", 
                "keywords": "bug error broken login app website not working crash"
            },
            "general_chat": {
                "risk": "LOW", 
                "keywords": "hello hi who are you weather joke thanks good morning"
            }
        }
        
        self.category_names = list(self.categories.keys())
        # Pre-compute embeddings for our category keywords (384-dimensional vectors)
        self.category_embeddings = self.model.encode(
            [self.categories[c]["keywords"] for c in self.category_names]
        )

    def classify(self, prompt: str) -> dict:
        """
        Embeds the user prompt and calculates Cosine Similarity against category keywords.
        """
        # Embed the incoming prompt
        prompt_embedding = self.model.encode([prompt])[0]
        
        # Calculate Cosine Similarity. Because MiniLM embeddings are normalized, 
        # a simple dot product gives us the exact cosine similarity instantly.
        similarities = np.dot(self.category_embeddings, prompt_embedding)
        
        # Find the index of the highest scoring category
        best_idx = np.argmax(similarities)
        best_category = self.category_names[best_idx]
        
        return {
            "category": best_category,
            "risk_level": self.categories[best_category]["risk"],
            "confidence": round(float(similarities[best_idx]), 4)
        }

# Initialize the model as a singleton so it only loads into memory once on startup
classifier = IntentClassifier()