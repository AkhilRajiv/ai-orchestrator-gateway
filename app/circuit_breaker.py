import time
from typing import Tuple

class CircuitBreaker:
    def __init__(self, redis_client, failure_threshold: int = 3, cooldown_seconds: int = 300):
        self.redis = redis_client
        self.threshold = failure_threshold
        self.cooldown = cooldown_seconds
        
        # Redis Keys matching your architecture
        self.breaker_key = "circuit_breaker:groq:failures"
        self.state_key = "circuit_breaker:groq:state"
        self.cooldown_key = "circuit_breaker:groq:cooldown_until"

    async def is_open(self) -> bool:
        """Check if the circuit breaker has tripped, handling autonomous HALF-OPEN generation."""
        raw_state = await self.redis.get(self.state_key)
        
        # FIX: Removed .decode('utf-8') because Redis is already returning strings
        state = raw_state if raw_state else "CLOSED"

        if state == "OPEN":
            raw_cooldown_until = await self.redis.get(self.cooldown_key)
            if raw_cooldown_until:
                cooldown_until = float(raw_cooldown_until)
                # If current epoch time has passed the target cooldown threshold
                if time.time() >= cooldown_until:
                    print("🔄 [CIRCUIT BREAKER] Cooldown window expired. Transitioning to HALF-OPEN canary state.")
                    await self.redis.set(self.state_key, "HALF-OPEN")
                    return False  # False allows the very next request to try passing through
                return True  # System is still actively in an OPEN block window
            return True
            
        return False

    async def record_failure(self):
        """Increment the failure counter. Trip the breaker if threshold is reached or if canary fails."""
        raw_state = await self.redis.get(self.state_key)
        
        # FIX: Removed .decode('utf-8')
        state = raw_state if raw_state else "CLOSED"
        
        # If the canary request fails while in HALF-OPEN, immediately fast-trip back to OPEN
        if state == "HALF-OPEN":
            cooldown_target = time.time() + self.cooldown
            print(f"🚨 [CIRCUIT BREAKER] Canary probe failed! Instantly returning to OPEN state for {self.cooldown}s.")
            await self.redis.set(self.state_key, "OPEN")
            await self.redis.set(self.cooldown_key, str(cooldown_target))
            await self.redis.delete(self.breaker_key)
            return

        # Normal sliding-window counting logic
        failures = await self.redis.incr(self.breaker_key)
        if failures == 1:
            await self.redis.expire(self.breaker_key, 60) # 1 minute moving window
            
        if failures >= self.threshold:
            cooldown_target = time.time() + self.cooldown
            print(f"🚨 [CIRCUIT BREAKER] Threshold reached! Tripping breaker to OPEN state for {self.cooldown}s.")
            await self.redis.set(self.state_key, "OPEN")
            await self.redis.set(self.cooldown_key, str(cooldown_target))
            await self.redis.delete(self.breaker_key)

    async def record_success(self):
        """Clear failures and restore system status if a request succeeds."""
        raw_state = await self.redis.get(self.state_key)
        
        # FIX: Removed .decode('utf-8')
        state = raw_state if raw_state else "CLOSED"
        
        if state == "HALF-OPEN":
            print("✅ [CIRCUIT BREAKER] Canary request passed! Restoring infrastructure state to CLOSED.")
            
        await self.redis.set(self.state_key, "CLOSED")
        await self.redis.delete(self.breaker_key)
        await self.redis.delete(self.cooldown_key)

    def get_graceful_fallback(self, category: str) -> str:
        """Provide immediate category-aware text if the system is completely overwhelmed."""
        fallbacks = {
            "technical_support": "Our systems are under heavy load. Please try restarting your device or checking the documentation, and reach out again shortly.",
            "financial_policy": "We are experiencing high traffic. Please check our official policy documents on the billing portal.",
            "Software Architecture": "System compute resources are currently saturated. Please submit your architectural query again in a few minutes.",
            "default": "I am currently processing a massive influx of data and need a moment to catch up. Please try your request again shortly."
        }
        return fallbacks.get(category, fallbacks["default"])