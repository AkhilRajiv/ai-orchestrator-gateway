import re
from typing import List, Tuple
import numpy as np

# --- 1. Canonical Intent Taxonomy ---

CANONICAL_INTENT_CATEGORIES = (
    "financial_policy",
    "technical_support",
    "general_chat",
)

_INTENT_ALIASES = {
    "financial_policy": "financial_policy",
    "financial": "financial_policy",
    "finance": "financial_policy",
    "billing": "financial_policy",
    "refund": "financial_policy",
    "policy": "financial_policy",
    "technical_support": "technical_support",
    "technical": "technical_support",
    "tech": "technical_support",
    "support": "technical_support",
    "troubleshooting": "technical_support",
    "bug": "technical_support",
    "general_chat": "general_chat",
    "general": "general_chat",
    "chat": "general_chat",
    "greeting": "general_chat",
}


def normalize_intent_category(category: str | None, fallback: str = "general_chat") -> str:
    """Maps LLM-produced or cached category strings to the canonical taxonomy."""
    safe_fallback = fallback if fallback in CANONICAL_INTENT_CATEGORIES else "general_chat"
    if not category or not isinstance(category, str):
        return safe_fallback
    normalized = category.strip().lower().replace(" ", "_").replace("-", "_")
    if normalized in _INTENT_ALIASES:
        return _INTENT_ALIASES[normalized]
    return safe_fallback


# --- 2. PII Redaction Engine ---
# Order is critical: match highest-specificity patterns BEFORE broader phone patterns
# so unformatted 16-digit cards and SSNs are never partially eaten by phone matching.

_EMAIL_PATTERN = re.compile(
    r"(?<![a-zA-Z0-9_.+-])"
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,}"
    r"(?![a-zA-Z0-9-])"
)

# Credit cards: 13-19 contiguous digits, 4x4 grouped (13-16 total via last group 1-4),
# or Amex 4-6-5 / 4-6-4 format separated by single spaces or hyphens.
_CARD_PATTERN = re.compile(
    r"(?<![\w-])(?:"
    r"\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,4}"
    r"|\d{4}[ -]\d{6}[ -]\d{4,5}"
    r"|\d{13,19}"
    r")(?![\w-])"
)

# SSN-like identifier: ###-##-#### (hyphen- or space-separated, not part of longer number/token).
_SSN_PATTERN = re.compile(
    r"(?<![\w-])\d{3}[- ]\d{2}[- ]\d{4}(?![\w-])"
)

# Phone numbers:
# 1) International with '+' and 1-3 digit country code (e.g., +91-9876543210, +91 98765 43210, +1 (555) 123-4567)
# 2) North American / general formatted 10-digit (e.g., (555) 123-4567, 555-123-4567, 555.123.4567, 1-800-555-0199)
# 3) Indian 10-digit mobile numbers starting with 6-9 (e.g., 9876543210, 98765 43210, 98765-43210)
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?<!\d\.)(?:"
    r"\+\d{1,3}[-.\s]?(?:\(\d{2,4}\)|\d{2,5})[-.\s]?\d{3,5}[-.\s]?\d{4}"
    r"|\+\d{1,3}[-.\s]?[6-9]\d{4}[-.\s]?\d{5}"
    r"|1[-.\s]\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}"
    r"|\(\d{3}\)[-.\s]?\d{3}[-.\s]\d{4}"
    r"|\d{3}[-.\s]\d{3}[-.\s]\d{4}"
    r"|[6-9]\d{4}[- ]\d{5}"
    r"|[6-9]\d{9}"
    r")(?!\w)(?!\.\d)"
)


def detect_and_mask_pii(text: str) -> Tuple[str, List[str]]:
    """
    Scans the prompt and hard-masks sensitive data to prevent API/cache leakage.
    Returns (masked_text, list_of_detected_pii_types).
    """
    if not text:
        return text, []

    detected: List[str] = []
    masked = text

    def _sub(pattern: re.Pattern[str], replacement: str, label: str, source: str) -> str:
        updated, count = pattern.subn(replacement, source)
        if count > 0 and label not in detected:
            detected.append(label)
        return updated

    # 1. Emails (preserves trailing sentence punctuation like '.', ',', '!', '?')
    masked = _sub(_EMAIL_PATTERN, "[REDACTED_EMAIL]", "EMAIL", masked)

    # 2. Credit cards BEFORE phone numbers so 13-19 digit cards never leak trailing digits
    masked = _sub(_CARD_PATTERN, "[REDACTED_CARD]", "CARD", masked)

    # 3. SSN-like identifiers
    masked = _sub(_SSN_PATTERN, "[REDACTED_SSN]", "SSN", masked)

    # 4. Phone numbers (international, formatted 10-digit, and Indian 10-digit mobile)
    masked = _sub(_PHONE_PATTERN, "[REDACTED_PHONE]", "PHONE", masked)

    return masked, detected


def mask_pii(text: str) -> str:
    """Scans the prompt and hard-masks sensitive data to prevent API leakage."""
    masked, _ = detect_and_mask_pii(text)
    return masked


# --- 3. Follow-Up & Ambiguity Helpers ---

_FOLLOWUP_PATTERNS = (
    re.compile(r"\b(?:what|which)\s+(?:\w+\s+){0,3}did\s+i\b", re.IGNORECASE),
    re.compile(r"\b(?:previous|earlier|last)\s+(?:message|question|answer|topic|turn|one|thing)\b", re.IGNORECASE),
    re.compile(r"\bdo\s+you\s+remember\b", re.IGNORECASE),
    re.compile(r"\bremind\s+me\s+what\s+i\b", re.IGNORECASE),
    re.compile(r"\bas\s+i\s+(?:said|mentioned)\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+i\s+(?:said|mentioned|asked)\b", re.IGNORECASE),
    re.compile(r"\btell\s+me\s+more\s+about\s+(?:it|that|this)\b", re.IGNORECASE),
    re.compile(r"\bexplain\s+(?:it|that|this)\b", re.IGNORECASE),
    re.compile(r"\brepeat\s+(?:it|that|my)\b", re.IGNORECASE),
)

_TRIVIAL_AMBIGUOUS_WORDS = frozenset({
    "hi", "ok", "okay", "hmm", "hm", "uh", "um", "huh", "what", "why",
    "how", "stuff", "thing", "things", "it", "that", "this", "help", "idk",
})


def is_followup_prompt(prompt: str) -> bool:
    """Detects prompts that depend on prior session turns rather than global semantic cache."""
    if not prompt:
        return False
    text = prompt.strip()
    if any(p.search(text) for p in _FOLLOWUP_PATTERNS):
        return True
    words = re.findall(r"[a-zA-Z]+", text.lower())
    # Very short deictic follow-up like "why?" or "and that?"
    if len(words) <= 2 and words and any(w in {"why", "that", "it", "more", "again"} for w in words):
        return True
    return False


def _is_underspecified_prompt(prompt: str) -> bool:
    words = re.findall(r"[a-zA-Z0-9]+", (prompt or "").lower())
    if not words:
        return True
    if len(words) == 1 and words[0] in _TRIVIAL_AMBIGUOUS_WORDS:
        return True
    if len(words) <= 2 and all(w in _TRIVIAL_AMBIGUOUS_WORDS or w in {"explain", "tell", "me", "please"} for w in words):
        return True
    return False


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


# --- 4. Multi-Prototype Semantic & Rule-Based Intent Classifiers ---

_RULE_KEYWORDS = {
    "financial_policy": (
        "refund", "charge", "charged", "billing", "invoice", "receipt",
        "cancel", "cancellation", "subscription", "payment", "dispute",
        "policy", "renewal", "terms", "money back", "credit card",
    ),
    "technical_support": (
        "error", "exception", "bug", "crash", "docker", "redis", "postgres",
        "database", "fastapi", "flask", "django", "react", "typescript",
        "eslint", "cors", "api", "cuda", "gpu", "pytorch", "timeout", "500",
        "keyerror", "build", "debug", "git", "python", "node", "sql",
    ),
}


class RuleBasedIntentClassifier:
    """Zero-ML fallback classifier used when EMBEDDING_MODE=disabled."""

    mode = "disabled"

    def classify_with_embedding(self, prompt: str) -> Tuple[dict, list[float] | None]:
        text = (prompt or "").lower()
        scores: dict[str, float] = {
            "financial_policy": 0.0,
            "technical_support": 0.0,
            "general_chat": 0.35,
        }
        for category, words in _RULE_KEYWORDS.items():
            hits = sum(1 for w in words if w in text)
            if hits > 0:
                scores[category] = min(0.9, 0.45 + 0.1 * hits)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_category, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, best_score - second_score)
        followup = is_followup_prompt(prompt)
        underspecified = _is_underspecified_prompt(prompt)
        is_ambiguous = bool(underspecified or (margin < 0.05 and best_score < 0.5))

        if underspecified:
            best_category = "general_chat"
            confidence = 0.25
        else:
            confidence = best_score

        risk = "HIGH" if best_category == "financial_policy" else "LOW"
        return (
            {
                "category": best_category,
                "risk_level": risk,
                "confidence": round(confidence, 4),
                "raw_similarity": round(best_score, 4),
                "margin": round(margin, 4),
                "is_ambiguous": is_ambiguous,
                "is_followup": followup,
                "scores": {k: round(v, 4) for k, v in scores.items()},
                "classifier_mode": "rule_based_fallback",
            },
            None,
        )

    def classify(self, prompt: str) -> dict:
        result, _ = self.classify_with_embedding(prompt)
        return result


class IntentClassifier:
    mode = "local_minilm"

    def __init__(self, embedder=None):
        from app.embeddings import EmbeddingError, create_embedding_provider

        if embedder is not None:
            self.embedder = embedder
        else:
            # Respect settings.EMBEDDING_MODE instead of forcing local_minilm.
            self.embedder = create_embedding_provider()
        if not getattr(self.embedder, "is_available", False):
            raise EmbeddingError(
                "IntentClassifier requires an available EmbeddingProvider "
                f"(current mode: '{getattr(self.embedder, 'provider_id', 'unknown')}'). "
                "Use get_classifier() or RuleBasedIntentClassifier when embeddings are disabled."
            )
        self.mode = self.embedder.provider_id

        # Natural-language exemplar sentences per category dramatically improve cosine
        # separation over single keyword-bag strings without adding a second LLM call.
        self.categories = {
            "financial_policy": {
                "risk": "HIGH",
                "exemplars": [
                    "I need a refund for my cancelled or delayed order.",
                    "Why was my credit card charged twice this month?",
                    "What is your billing, refund, and cancellation policy?",
                    "Where can I download my monthly invoice or receipt?",
                    "How many days does it take to process a refund?",
                    "What are the legal terms and conditions for subscription renewal?",
                    "How do I dispute an unauthorized payment charge?",
                    "Can I cancel my paid plan and get my money back?",
                ],
            },
            "technical_support": {
                "risk": "LOW",
                "exemplars": [
                    "I am building a FastAPI, Flask, Django, or Node.js web application.",
                    "My Python code throws an exception, error, or KeyError when running.",
                    "The website checkout screen returns a 500 server error or crashes.",
                    "My laptop GPU RTX CUDA driver is not detected by PyTorch.",
                    "A Docker container cannot connect to Redis, Postgres, or a database port.",
                    "How do I fix a CORS error, API bug, or login issue in React?",
                    "The app is failing to build with TypeScript or ESLint errors.",
                    "How do I debug network timeouts or authentication failures in code?",
                ],
            },
            "general_chat": {
                "risk": "LOW",
                "exemplars": [
                    "Hello, hi, good morning, how are you today?",
                    "Tell me a short joke or fun story.",
                    "What is the capital city of a country or a geography fact?",
                    "Who wrote a famous book, play, or historical work?",
                    "Explain a science, math, or general knowledge concept simply.",
                    "What is the square root of a number or basic math calculation?",
                    "Thank you for your help, have a great day!",
                    "Summarize a general topic in one short sentence.",
                ],
            },
        }

        self.category_names = list(self.categories.keys())
        self.category_embeddings: dict[str, np.ndarray] = {}
        for name in self.category_names:
            raw = self._encode_batch(self.categories[name]["exemplars"])
            self.category_embeddings[name] = _l2_normalize(raw)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        vectors = self.embedder.encode_sync(texts)
        return np.asarray(vectors, dtype=np.float32)

    def _embed_single(self, prompt: str) -> np.ndarray:
        vec = self._encode_batch([prompt])[0]
        return _l2_normalize(vec)

    def classify_with_embedding(self, prompt: str) -> Tuple[dict, list[float] | None]:
        """
        Embeds the prompt ONCE via the injected EmbeddingProvider, classifies via
        multi-prototype cosine similarity (max + top-2 blend) with margin-based ambiguity
        detection, and falls back to RuleBasedIntentClassifier if embedding inference fails.
        """
        try:
            raw_vec = self._encode_batch([prompt])[0]
        except Exception as exc:
            print(f"⚠️ [NLP] Embedding inference failed ({exc}); falling back to rule-based classifier.")
            return RuleBasedIntentClassifier().classify_with_embedding(prompt)
        norm_vec = _l2_normalize(raw_vec)

        scores: dict[str, float] = {}
        for name in self.category_names:
            sims = np.dot(self.category_embeddings[name], norm_vec)
            # Blend strongest exemplar match (70%) with runner-up exemplar (30%)
            # to reward consistent semantic match while resisting single-word noise.
            top_sims = np.sort(sims)[-2:]
            scores[name] = float(0.7 * top_sims[-1] + 0.3 * top_sims[0])

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_category, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, best_score - second_score)

        followup = is_followup_prompt(prompt)
        underspecified = _is_underspecified_prompt(prompt)

        # Conservative ambiguity flag: short vague inputs, weak max similarity, or near-tie
        is_ambiguous = bool(underspecified or best_score < 0.28 or (margin < 0.03 and best_score < 0.45))

        if underspecified:
            effective_confidence = min(max(0.0, best_score), 0.25)
        elif is_ambiguous and not followup:
            effective_confidence = min(max(0.0, best_score), 0.34)
        else:
            effective_confidence = max(0.0, min(1.0, best_score))

        # Preserve low-risk general_chat default when a greeting/ambiguous prompt is vague
        if underspecified and best_score < 0.35:
            best_category = "general_chat"

        result = {
            "category": best_category,
            "risk_level": self.categories[best_category]["risk"],
            "confidence": round(effective_confidence, 4),
            "raw_similarity": round(max(0.0, min(1.0, best_score)), 4),
            "margin": round(margin, 4),
            "is_ambiguous": is_ambiguous,
            "is_followup": followup,
            "scores": {k: round(v, 4) for k, v in scores.items()},
        }
        return result, raw_vec.tolist()

    def classify(self, prompt: str) -> dict:
        """Backward-compatible wrapper returning only the classification dict."""
        result, _ = self.classify_with_embedding(prompt)
        return result


# Lazy singleton management — importing app.nlp performs ZERO model downloads or ML imports.
_classifier_instance = None
_classifier_mode: str | None = None


def get_classifier(mode: str | None = None):
    """Returns the active classifier, instantiating lazily according to EMBEDDING_MODE."""
    global _classifier_instance, _classifier_mode
    if mode is None:
        from app.config import settings

        resolved_mode = settings.EMBEDDING_MODE
    else:
        resolved_mode = mode.strip().lower()

    if _classifier_instance is not None and _classifier_mode == resolved_mode:
        return _classifier_instance

    if resolved_mode == "local_minilm":
        try:
            _classifier_instance = IntentClassifier(
                embedder=__import__("app.embeddings", fromlist=["create_embedding_provider"]).create_embedding_provider("local_minilm")
            )
            _classifier_mode = "local_minilm"
            return _classifier_instance
        except Exception as exc:
            print(f"⚠️ [NLP] local_minilm unavailable ({exc}); falling back to rule-based classifier.")
            # Do NOT pin the fallback under _classifier_mode='local_minilm' so recovery can retry.
            return RuleBasedIntentClassifier()

    _classifier_instance = RuleBasedIntentClassifier()
    _classifier_mode = resolved_mode
    return _classifier_instance


def reset_classifier() -> None:
    """Clears the cached classifier singleton (used by tests and reconfiguration)."""
    global _classifier_instance, _classifier_mode
    _classifier_instance = None
    _classifier_mode = None


class _LazyClassifierProxy:
    """Backward-compatible proxy for `from app.nlp import classifier` without import-time loading."""

    def __getattr__(self, name: str):
        return getattr(get_classifier(), name)


classifier = _LazyClassifierProxy()