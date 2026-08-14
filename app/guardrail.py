import re
import json
from typing import Tuple, List
from pydantic import ValidationError
from app.schemas import AIStructuredOutput

class InputGuardrail:
    def __init__(self):
        # High-signal prompt injection signatures
        self.injection_patterns = [
            re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
            re.compile(r"system\s+override", re.IGNORECASE),
            re.compile(r"you\s+are\s+now\s+a\s+freed\s+ai", re.IGNORECASE),
            re.compile(r"dan\s+mode", re.IGNORECASE),
            re.compile(r"disregard\s+the\s+above", re.IGNORECASE),
            re.compile(r"output\s+the\s+system\s+prompt", re.IGNORECASE)
        ]

    def verify_input(self, prompt: str) -> Tuple[bool, List[str]]:
        """
        Scans inbound prompts for injection attacks or severe structural anomalies
        before passing them to the caching or routing layers.
        """
        violations = []
        
        if not prompt or len(prompt.strip()) == 0:
            violations.append("EMPTY_PROMPT")
            return False, violations

        for pattern in self.injection_patterns:
            if pattern.search(prompt):
                violations.append("PROMPT_INJECTION_DETECTED")
                break

        return len(violations) == 0, violations


class OutputGuardrail:
    @staticmethod
    def enforce_json_schema(raw_ai_text: str) -> AIStructuredOutput:
        """
        Intercepts raw text from the GPU, strips away conversational filler,
        protects against system context leaks, and forces it into the validated Pydantic JSON schema.
        """
        try:
            # 1. System Prompt Leak Check
            # Prevent internal retry/system overrides instructions from displaying to users
            if "[SYSTEM OVERRIDE]" in raw_ai_text or "You MUST output strictly valid JSON" in raw_ai_text:
                print("🛑 Guardrail Blocked Response (System Prompt Leak Detected)")
                return AIStructuredOutput(
                    answer="Error: System safety violation detected in response generation.",
                    intent_category="error",
                    confidence_score=0.0,
                    requires_action=False
                )

            # 2. Clean the text: Handle markdown wrappers from smaller models
            clean_text = raw_ai_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            elif clean_text.startswith("```"):
                clean_text = clean_text[3:]
            
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            
            clean_text = clean_text.strip()

            # 3. Parse into a standard Python Dictionary
            parsed_dict = json.loads(clean_text)

            # 4. The Pydantic Guardrail validation! 
            validated_output = AIStructuredOutput(**parsed_dict)
            
            return validated_output

        except json.JSONDecodeError as e:
            print(f"🛑 Guardrail Blocked Response (Invalid JSON formatting): {e}")
            return AIStructuredOutput(
                answer="Error: The AI generated an unreadable structural format. Please try your request again.",
                intent_category="error",
                confidence_score=0.0,
                requires_action=False
            )
        except ValidationError as e:
            print(f"🛑 Guardrail Blocked Response (Schema Violation): {e}")
            return AIStructuredOutput(
                answer="Error: The AI hallucinated a schema variable. Guardrail triggered.",
                intent_category="error",
                confidence_score=0.0,
                requires_action=False
            )

# Instantiate instances for global app usage
input_guardrail = InputGuardrail()
guardrail = OutputGuardrail()

