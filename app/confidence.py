import math
import numpy as np
from typing import List, Tuple
from app.config import settings


class TriFactorConfidenceEngine:
    def __init__(self):
        # Baseline penalties
        self.STRUCTURAL_PENALTY = 0.50
        self.SEMANTIC_PENALTY = 0.20
        self.LOGIT_WARNING_THRESHOLD = 0.65

    def calculate(
        self,
        transition_scores: np.ndarray | None,
        is_valid_json: bool,
        intent_confidence: float = 1.0,
        skip_semantic_drift: bool = False,
    ) -> Tuple[float, List[str]]:
        """
        Factor 1: Logits (Math)
        Factor 2: Structure (JSON/Pydantic validation)
        Factor 3: Semantic Drift (calibrated multi-prototype cosine similarity)
        """
        reasons: List[str] = []

        # --- FACTOR 1: Mathematical Logit Confidence ---
        if transition_scores is None:
            reasons.append("MISSING_LOGITS")
            base_confidence = 0.0
        else:
            try:
                scores = np.asarray(transition_scores, dtype=np.float64).ravel()
            except (TypeError, ValueError):
                reasons.append("INVALID_LOGITS")
                scores = np.array([], dtype=np.float64)

            if scores.size == 0:
                if "INVALID_LOGITS" not in reasons:
                    reasons.append("MISSING_LOGITS")
                base_confidence = 0.0
            elif np.isnan(scores).any() or np.isinf(scores).any():
                reasons.append("NON_FINITE_LOGITS")
                base_confidence = 0.0
            elif np.any(scores > 0.0):
                reasons.append("INVALID_LOGITS")
                base_confidence = 0.0
            else:
                safe_scores = np.clip(scores, -100.0, 0.0)
                token_probabilities = np.exp(safe_scores)
                mean_prob = float(np.mean(token_probabilities))
                if not math.isfinite(mean_prob):
                    reasons.append("NON_FINITE_LOGITS")
                    base_confidence = 0.0
                else:
                    base_confidence = mean_prob

        if base_confidence < self.LOGIT_WARNING_THRESHOLD:
            reasons.append("LOW_LOGIT_CONFIDENCE")

        # --- FACTOR 2: Structural Integrity ---
        if not is_valid_json:
            base_confidence -= self.STRUCTURAL_PENALTY
            reasons.append("STRUCTURAL_FAILURE")

        # --- FACTOR 3: Semantic Drift ---
        # Conversational follow-ups naturally lack standalone topic keywords; don't penalize them.
        if not skip_semantic_drift:
            try:
                safe_intent_conf = float(intent_confidence)
            except (TypeError, ValueError):
                safe_intent_conf = float("nan")

            if not math.isfinite(safe_intent_conf) or safe_intent_conf < settings.INTENT_DRIFT_HIGH_THRESHOLD:
                base_confidence -= self.SEMANTIC_PENALTY
                reasons.append("HIGH_SEMANTIC_DRIFT")
            elif safe_intent_conf < settings.INTENT_DRIFT_MODERATE_THRESHOLD:
                base_confidence -= 0.05
                reasons.append("MODERATE_SEMANTIC_DRIFT")

        # Guard against NaN/inf before clamping (note: max(0.01, min(0.99, nan)) == 0.99 in Python!)
        if not math.isfinite(base_confidence):
            if "NON_FINITE_LOGITS" not in reasons:
                reasons.append("NON_FINITE_LOGITS")
            final_score = 0.01
        else:
            final_score = max(0.01, min(0.99, base_confidence))

        return round(final_score, 4), reasons


# Instantiate a global engine to use across the app
confidence_engine = TriFactorConfidenceEngine()