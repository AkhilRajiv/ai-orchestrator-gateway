import os
from dotenv import load_dotenv

# 1. FORCE PYTHON TO READ THE D: DRIVE RULE FIRST
load_dotenv()
print(f"🔒 Storage Lock Engaged. Routing all downloads to: {os.environ.get('HF_HOME')}\n")

# 2. NOW we are allowed to import the heavy AI libraries
import time
import torch
from app.local_ml import LocalInferenceEngine

print("--- 🚀 STAGE 5: LOCAL GPU ISOLATION TEST ---")

if torch.cuda.is_available():
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"📊 Total VRAM: {round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)} GB\n")
else:
    print("❌ WARNING: GPU not detected. PyTorch will use CPU (Very Slow).\n")

print("Initializing Qwen Engine... (Downloading directly to D: Drive)")
engine = LocalInferenceEngine()

system_prompt = "You are a highly intelligent, concise AI assistant."
user_prompt = "Explain the concept of an API gateway in exactly one short sentence."

print(f"\n👤 User: {user_prompt}")
print("🧠 AI is thinking (Watch your GPU fans spin up!)...\n")

start_time = time.perf_counter()
response_text, transition_scores = engine.generate(system_prompt=system_prompt, user_prompt=user_prompt)
end_time = time.perf_counter()

print(f"🤖 AI Response: {response_text}\n")
print(f"📊 Transition scores count: {len(transition_scores)} | dtype: {transition_scores.dtype}\n")
print(f"⏱️ Time taken: {round(end_time - start_time, 2)} seconds")
print("✅ Test Complete!")