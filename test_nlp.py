import json
from app.nlp import mask_pii, classifier

print("\n🚀 Starting NLP Isolation Test...\n")

# --- 1. Test PII Redaction ---
raw_text = "My email is swiggy_user@gmail.com and my phone number is +91-9876543210. I also used card 4111-2222-3333-4444."
safe_text = mask_pii(raw_text)

print("--- 🛡️ PII REDACTION TEST ---")
print(f"RAW:  {raw_text}")
print(f"SAFE: {safe_text}\n")

# --- 2. Test Intent Classification ---
test_prompts = [
    "I need to cancel my food order and get a refund immediately.",
    "The checkout screen is throwing a 500 server error when I click pay.",
    "Hey there, what is the weather like today?"
]

print("--- 🧠 SEMANTIC CLASSIFICATION TEST ---")
for prompt in test_prompts:
    result = classifier.classify(prompt)
    print(f"Prompt: '{prompt}'")
    print(f"Result: {json.dumps(result, indent=2)}\n")

print("✅ Test Complete!")