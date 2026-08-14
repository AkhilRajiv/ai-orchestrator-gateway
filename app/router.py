import os
import json
import asyncio
from groq import AsyncGroq
from app.confidence import confidence_engine
from app.circuit_breaker import CircuitBreaker 

class HybridRouter:
    def __init__(self, local_engine, redis_client): 
        self.local_engine = local_engine
        
        # Initialize Groq connection securely
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_client = AsyncGroq(api_key=self.groq_api_key) if self.groq_api_key else None
        
        # Initialize the Circuit Breaker
        self.breaker = CircuitBreaker(redis_client)

    async def generate_response(self, user_prompt: str, system_context: str, has_pii: bool, confidence_score: float, gpu_semaphore: asyncio.Semaphore, intent_category: str) -> tuple:
        
        # Safely import the gauge locally to avoid Python Circular Import crashes!
        from app.main import GPU_SATURATION_GAUGE

        # RULE 1: The Hard Privacy Gate (Unbreakable)
        if has_pii:
            print("🔒 [ROUTER] PII detected. Forcing strict LOCAL GPU routing. User must wait in queue.")
            GPU_SATURATION_GAUGE.inc() # 🟢 FORCE DIAL UP
            try:
                return await self._execute_local(user_prompt, system_context, gpu_semaphore, intent_confidence=confidence_score, is_privacy_lock=True)
            finally:
                GPU_SATURATION_GAUGE.dec() # 🔴 FORCE DIAL DOWN

        # RULE 2: Traffic Load Balancing
        is_breaker_open = await self.breaker.is_open()
        
        # If the GPU is busy, the breaker is healthy, and we have Groq... shunt the traffic!
        if gpu_semaphore.locked() and not is_breaker_open and self.groq_client:
            print("🌊 [ROUTER] Queue Pressure High! Local GPU is saturated. Shunting traffic to Groq Cloud.")
            try:
                response, source, math_conf, reasons = await self._execute_cloud(user_prompt, system_context)
                await self.breaker.record_success()
                return response, "groq_cloud_load_balance", math_conf, reasons 
            except Exception as e:
                print(f"⚠️ [ROUTER] Groq Cloud failed during load balance: {e}. Falling back to Local Queue.")
                await self.breaker.record_failure()

        # RULE 3: The Confidence Threshold & CIRCUIT BREAKER
        if confidence_score < 0.70 and self.groq_client and not is_breaker_open:
            print(f"☁️ [ROUTER] Low confidence ({confidence_score:.2f}). Routing to GROQ Cloud for heavy lifting.")
            try:
                response, source, math_conf, reasons = await self._execute_cloud(user_prompt, system_context)
                await self.breaker.record_success()
                return response, source, math_conf, reasons
            except Exception as e:
                print(f"⚠️ [ROUTER] Groq Cloud failed: {e}. Executing Hardware Failover to LOCAL GPU.")
                await self.breaker.record_failure()
                
                GPU_SATURATION_GAUGE.inc() # 🟢 FORCE DIAL UP
                try:
                    return await self._execute_local(user_prompt, system_context, gpu_semaphore, intent_confidence=confidence_score, failover=True)
                finally:
                    GPU_SATURATION_GAUGE.dec() # 🔴 FORCE DIAL DOWN

        # DEFAULT: Normal Operation (GPU is free, confidence is high, or breaker is open)
        print(f"💻 [ROUTER] System stable. Executing standard LOCAL GPU routing.")
        
        GPU_SATURATION_GAUGE.inc() # 🟢 FORCE DIAL UP
        try:
            return await self._execute_local(user_prompt, system_context, gpu_semaphore, intent_confidence=confidence_score)
        finally:
            GPU_SATURATION_GAUGE.dec() # 🔴 FORCE DIAL DOWN

    async def _execute_local(self, prompt: str, context: str, semaphore: asyncio.Semaphore, intent_confidence: float = 1.0, is_privacy_lock=False, failover=False) -> tuple:
        """Executes safely on your RTX 4050 using the thread bridge and calculates true math confidence."""
        
        if is_privacy_lock:
            source_name = "local_rtx_4050_privacy_lock"
        elif failover:
            source_name = "local_rtx_4050_failover"
        else:
            source_name = "local_rtx_4050"

        async with semaphore:
            # --- ATTEMPT 1 ---
            raw_ai_text, transition_scores = await asyncio.to_thread(
                self.local_engine.generate, context, prompt
            )
            
            # Quick Structural Validation
            is_valid_json = True
            try:
                json.loads(raw_ai_text)
            except json.JSONDecodeError:
                is_valid_json = False
                
            # Math vs LLM: Calculate true deterministic confidence using localized NumPy evaluation
            final_score, reasons = confidence_engine.calculate(transition_scores, is_valid_json, intent_confidence)
            
            # --- V4 DECISION ENGINE: THE REPAIR STRATEGY ---
            if "STRUCTURAL_FAILURE" in reasons or "LOW_LOGIT_CONFIDENCE" in reasons:
                print(f"⚠️ [DECISION ENGINE] AI Failure detected: {reasons}. Initiating Repair Strategy...")
                
                repair_prompt = prompt + "\n\n[SYSTEM OVERRIDE]: Your previous attempt failed. You MUST output strictly valid JSON. Do not hallucinate. Safely escape your characters."
                
                # --- ATTEMPT 2 (The Retry Loop) ---
                raw_ai_text, transition_scores = await asyncio.to_thread(
                    self.local_engine.generate, context, repair_prompt
                )
                
                try:
                    json.loads(raw_ai_text)
                    is_valid_json = True
                except json.JSONDecodeError:
                    is_valid_json = False
                    
                final_score, reasons = confidence_engine.calculate(transition_scores, is_valid_json, intent_confidence)
                print(f"🔄 [DECISION ENGINE] Repair Complete. Post-Repair Math Score: {final_score}")

        return raw_ai_text, source_name, final_score, reasons

    async def _execute_cloud(self, prompt: str, context: str) -> tuple:
        """Executes rapidly on Groq, forcing the exact same JSON schema as the local model."""
        json_instruction = r"""
        You are a strict API backend. You MUST respond ONLY with a valid JSON object. 
        CRITICAL ESCAPING RULE: If your answer includes computer code or quotes, you MUST safely escape them to maintain valid JSON. Use \n for newlines and \" for double quotes inside your answer string. Do NOT wrap your output in ```json blocks.
        You must replace the ALL_CAPS placeholders with your actual calculated data:
        {
            "answer": "YOUR DIRECT AND CONCISE ANSWER HERE",
            "intent_category": "YOUR CATEGORY HERE",
            "confidence_score": FLOAT_VALUE_BETWEEN_0_01_AND_0_99,
            "requires_action": BOOLEAN_TRUE_OR_FALSE
        }
        """
        response = await self.groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": f"{context}\n\n{json_instruction}"},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.1-8b-instant", 
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        return response.choices[0].message.content, "groq_cloud", 0.95, ["CLOUD_INFERENCE_OK"]