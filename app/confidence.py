import numpy as np
from typing import List, Tuple

class TriFactorConfidenceEngine:
    def __init__(self):
        # Baseline penalties
        self.STRUCTURAL_PENALTY = 0.50
        self.SEMANTIC_PENALTY = 0.20
        self.LOGIT_WARNING_THRESHOLD = 0.65

    def calculate(
        self, 
        transition_scores: np.ndarray, 
        is_valid_json: bool, 
        intent_confidence: float = 1.0
    ) -> Tuple[float, List[str]]:
        """
        Factor 1: Logits (Math)
        Factor 2: Structure (JSON/Pydantic validation)
        Factor 3: Semantic Drift (Topic relevance based on classifier intent)
        """
        reasons = []

        # --- FACTOR 1: Mathematical Logit Confidence ---
        if transition_scores is None or len(transition_scores) == 0:
            reasons.append("MISSING_LOGITS")
            base_confidence = 0.0
        else:
            # Convert log probabilities back to standard percentages (0.0 to 1.0)
            token_probabilities = np.exp(transition_scores)
            # Take the mean probability across all generated tokens
            base_confidence = float(np.mean(token_probabilities))

        if base_confidence < self.LOGIT_WARNING_THRESHOLD:
            reasons.append("LOW_LOGIT_CONFIDENCE")

        # --- FACTOR 2: Structural Integrity ---
        if not is_valid_json:
            base_confidence -= self.STRUCTURAL_PENALTY
            reasons.append("STRUCTURAL_FAILURE")

        # --- FACTOR 3: Semantic Drift ---
        # Penalize the final score based on how far the prompt has drifted from known policies
        if intent_confidence < 0.65:
            base_confidence -= self.SEMANTIC_PENALTY
            reasons.append("HIGH_SEMANTIC_DRIFT")
        elif intent_confidence < 0.85:
            base_confidence -= 0.05
            reasons.append("MODERATE_SEMANTIC_DRIFT")

        # Clamp the final score strictly between 0.01 and 0.99
        final_score = max(0.01, min(0.99, base_confidence))

        return round(final_score, 4), reasons

# Instantiate a global engine to use across the app
confidence_engine = TriFactorConfidenceEngine()