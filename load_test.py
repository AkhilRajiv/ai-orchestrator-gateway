import requests
import concurrent.futures
import time

API_URL = "http://127.0.0.1:8000/api/v1/chat"

# We are sending 5 prompts at the exact same millisecond.
# Prompt 1 is massive. It will hit the API first, lock the RTX 4050, and take a long time.
# Prompts 2-5 will hit the API while the GPU is locked, triggering the Groq Load Balancer!
PAYLOADS = [
    # 1. Has PII! Forces Local GPU routing and locks the semaphore.
    {"prompt": "My email is admin@test.com. Write a massive, detailed 1000-word essay on the fall of the Roman Empire.", "session_id": "user_1"},
    
    # 2-5. No PII. These will hit the queue, see the GPU is busy, and shunt to Groq Cloud.
    {"prompt": "What is the capital of Japan?", "session_id": "user_2"},
    {"prompt": "Give me a quick recipe for pancakes.", "session_id": "user_3"},
    {"prompt": "Who wrote Hamlet?", "session_id": "user_4"},
    {"prompt": "What is the square root of 144?", "session_id": "user_5"}
]

def send_request(payload):
    print(f"🚀 Sending: {payload['prompt'][:30]}...")
    start_time = time.time()
    
    try:
        response = requests.post(API_URL, json=payload, headers={"Content-Type": "application/json"})
        data = response.json()
        duration = time.time() - start_time
        
        source = data.get("metadata", {}).get("source", "unknown")
        print(f"✅ [{duration:.2f}s] Source: {source} | Prompt: {payload['prompt'][:20]}...")
    except Exception as e:
        print(f"❌ Failed: {e}")

if __name__ == "__main__":
    print("⚠️ INITIATING V4 QUEUE-PRESSURE DOOMSDAY TEST ⚠️\n")
    start_all = time.time()
    
    # Use a ThreadPool to fire all 5 requests simultaneously
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        executor.map(send_request, PAYLOADS)
        
    print(f"\n🏁 Total Test Time: {time.time() - start_all:.2f} seconds")