import re
import time
from app.metrics import record_circuit_breaker_metric, record_provider_circuit_breaker_metric

_PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")

# Atomic Lua script for checking breaker state and acquiring a single HALF-OPEN canary probe.
# Returns: 1 if breaker is OPEN / probe already in-flight (block call)
#          0 if call is allowed (CLOSED or this caller won the HALF-OPEN probe lease)
_CHECK_AND_ACQUIRE_LUA = """
local state_key = KEYS[1]
local cooldown_key = KEYS[2]
local probe_key = KEYS[3]

local now = tonumber(ARGV[1])
local probe_ttl = tonumber(ARGV[2])

local state = redis.call('GET', state_key)
if not state or state == 'CLOSED' then
    return 0
end

if state == 'OPEN' then
    local raw_cooldown = redis.call('GET', cooldown_key)
    local cooldown_until = tonumber(raw_cooldown)
    if (not cooldown_until) or (now >= cooldown_until) then
        redis.call('SET', state_key, 'HALF-OPEN')
        redis.call('SET', probe_key, '1', 'EX', probe_ttl)
        return 0
    end
    return 1
end

if state == 'HALF-OPEN' then
    local acquired = redis.call('SET', probe_key, '1', 'NX', 'EX', probe_ttl)
    if acquired then
        return 0
    end
    return 1
end

return 0
"""

# Atomic Lua script for recording a failure.
# Returns: resulting state string ('CLOSED' or 'OPEN')
_RECORD_FAILURE_LUA = """
local state_key = KEYS[1]
local breaker_key = KEYS[2]
local cooldown_key = KEYS[3]
local probe_key = KEYS[4]

local threshold = tonumber(ARGV[1])
local cooldown_target = ARGV[2]
local window_seconds = tonumber(ARGV[3])

local state = redis.call('GET', state_key)
if not state then
    state = 'CLOSED'
end

if state == 'HALF-OPEN' then
    redis.call('SET', state_key, 'OPEN')
    redis.call('SET', cooldown_key, cooldown_target)
    redis.call('DEL', breaker_key, probe_key)
    return 'OPEN'
end

if state == 'OPEN' then
    if redis.call('EXISTS', cooldown_key) == 0 then
        redis.call('SET', cooldown_key, cooldown_target)
    end
    return 'OPEN'
end

local failures = redis.call('INCR', breaker_key)
local ttl = redis.call('TTL', breaker_key)
if failures == 1 or ttl == -1 then
    redis.call('EXPIRE', breaker_key, window_seconds)
end

if failures >= threshold then
    redis.call('SET', state_key, 'OPEN')
    redis.call('SET', cooldown_key, cooldown_target)
    redis.call('DEL', breaker_key, probe_key)
    return 'OPEN'
end

return 'CLOSED'
"""

# Atomic Lua script for resetting the circuit breaker on success.
_RECORD_SUCCESS_LUA = """
local state_key = KEYS[1]
local breaker_key = KEYS[2]
local cooldown_key = KEYS[3]
local probe_key = KEYS[4]

local prev = redis.call('GET', state_key) or 'CLOSED'
redis.call('SET', state_key, 'CLOSED')
redis.call('DEL', breaker_key, cooldown_key, probe_key)
return prev
"""


class CircuitBreaker:
    def __init__(
        self,
        redis_client,
        failure_threshold: int = 3,
        cooldown_seconds: int = 300,
        failure_window_seconds: int = 60,
        probe_lease_seconds: int = 30,
        provider_id: str = "groq",
    ):
        normalized_id = (provider_id or "").strip().lower()
        if not _PROVIDER_ID_PATTERN.match(normalized_id):
            raise ValueError(
                "provider_id must match ^[a-z0-9][a-z0-9_-]{0,47}$"
            )

        self.redis = redis_client
        self.provider_id = normalized_id
        self.threshold = failure_threshold
        self.cooldown = cooldown_seconds
        self.failure_window = failure_window_seconds
        self.probe_lease = probe_lease_seconds

        # Preserve exact legacy Redis keys for 'groq' so existing observability & tests stay intact.
        # All other providers receive isolated cb:{provider_id}:* keys.
        self._is_legacy_groq = normalized_id == "groq"
        prefix = "circuit_breaker:groq" if self._is_legacy_groq else f"cb:{normalized_id}"
        self.breaker_key = f"{prefix}:failures"
        self.state_key = f"{prefix}:state"
        self.cooldown_key = f"{prefix}:cooldown_until"
        self.probe_key = f"{prefix}:probe_lock"

    def _record_metric(self, state: str) -> None:
        # Always update the provider-labelled gauge.
        # Only the legacy Groq breaker writes the unlabeled Groq Prometheus gauge
        # so failures in provider B never overwrite provider A's legacy metric.
        record_provider_circuit_breaker_metric(self.provider_id, state)
        if self._is_legacy_groq:
            record_circuit_breaker_metric(state)

    async def get_state(self) -> str:
        """Reads current circuit breaker state and refreshes the legacy gauge for Groq."""
        raw_state = await self.redis.get(self.state_key)
        state = raw_state.decode("utf-8") if isinstance(raw_state, bytes) else (raw_state or "CLOSED")
        self._record_metric(state)
        return state

    async def is_open(self) -> bool:
        """
        Atomically checks whether the circuit breaker blocks outbound cloud traffic.
        When OPEN cooldown expires, transitions to HALF-OPEN and grants a single
        time-bounded canary probe lease.
        """
        blocked = await self.redis.eval(
            _CHECK_AND_ACQUIRE_LUA,
            3,
            self.state_key,
            self.cooldown_key,
            self.probe_key,
            str(time.time()),
            str(self.probe_lease),
        )
        is_blocked = bool(int(blocked))
        if is_blocked:
            await self.get_state()
        return is_blocked

    async def record_failure(self) -> str:
        """Atomically increments failures and trips the breaker (or re-trips from HALF-OPEN)."""
        cooldown_target = str(time.time() + self.cooldown)
        new_state = await self.redis.eval(
            _RECORD_FAILURE_LUA,
            4,
            self.state_key,
            self.breaker_key,
            self.cooldown_key,
            self.probe_key,
            str(self.threshold),
            cooldown_target,
            str(self.failure_window),
        )
        state_str = new_state.decode("utf-8") if isinstance(new_state, bytes) else str(new_state)
        self._record_metric(state_str)
        if state_str == "OPEN":
            print(f"🚨 [CIRCUIT BREAKER:{self.provider_id}] Circuit is OPEN for {self.cooldown}s.")
        return state_str

    async def record_success(self) -> None:
        """Atomically clears failure counters, releases probe lock, and restores CLOSED."""
        prev = await self.redis.eval(
            _RECORD_SUCCESS_LUA,
            4,
            self.state_key,
            self.breaker_key,
            self.cooldown_key,
            self.probe_key,
        )
        prev_str = prev.decode("utf-8") if isinstance(prev, bytes) else str(prev)
        self._record_metric("CLOSED")
        if prev_str == "HALF-OPEN":
            print(f"✅ [CIRCUIT BREAKER:{self.provider_id}] Canary request passed! Restoring infrastructure state to CLOSED.")

    def get_graceful_fallback(self, category: str) -> str:
        """Provide immediate category-aware text when both cloud and local inference fail."""
        fallbacks = {
            "technical_support": "Our systems are under heavy load. Please try restarting your device or checking the documentation, and reach out again shortly.",
            "financial_policy": "We are experiencing high traffic. Please check our official policy documents on the billing portal.",
            "general_chat": "I am currently processing a high influx of requests and need a moment to catch up. Please try again shortly.",
            "default": "I am currently processing a massive influx of data and need a moment to catch up. Please try your request again shortly.",
        }
        return fallbacks.get(category, fallbacks["default"])