import os
from dotenv import load_dotenv
import torch
import numpy as np  # <-- NEW: Required for the math arrays
from typing import Tuple  # <-- NEW: Required for the return signature
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.config import settings

# 1. Load .env so HF_HOME points to your D: drive cache
load_dotenv()

class LocalInferenceEngine:
    def __init__(self):
        # The 1.5 Billion Parameter Powerhouse
        self.model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"\n⚙️ Booting Local PyTorch Engine on: {self.device.upper()}...")
        print(f"📂 Cache Location: {os.environ.get('HF_HOME', 'Default C: Drive')}")
        
        # Load the Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        
        # Load the Model in Half-Precision (bfloat16) to maximize 6GB VRAM
        # FIX APPLIED: Removed device_map="auto" and appended .to(self.device)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16
        ).to(self.device)
        
        print("✅ Local PyTorch Engine Ready!\n")

    # <-- NEW: Notice the return signature now expects both a string and a numpy array
    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> Tuple[str, np.ndarray]:
        """Generates a response using the local model, heavily prompted for strict JSON output."""
        
        # --- STAGE 6 JSON INSTRUCTION ---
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
        # Combine the router's context with our strict JSON rules
        full_system_prompt = f"{system_prompt}\n\n{json_instruction}"

        messages = [
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        
        # --- CRITICAL V4 UPDATE: LOGIT EXTRACTION ---
        outputs = self.model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3, 
            do_sample=True,
            return_dict_in_generate=True,  # Forces HF to return an object with scores
            output_scores=True             # Tells HF to save the raw math (logits)
        )
        
        # 1. Isolate the newly generated tokens (ignoring the prompt tokens)
        input_length = model_inputs.input_ids.shape[1]
        generated_tokens = outputs.sequences[0, input_length:]
        
        # 2. Decode the text for the user
        raw_ai_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # 3. Compute log probabilities (transition scores) from the raw math
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )
        
        # 4. Move the tensor from the RTX 4050's VRAM back to the CPU as a NumPy array
        transition_scores_np = transition_scores[0].cpu().numpy()
        
        # Return BOTH the text payload and the mathematical probabilities
        return raw_ai_text, transition_scores_np