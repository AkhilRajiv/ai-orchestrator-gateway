-- Durable audit metadata schema for AI Response Orchestrator Gateway.
-- Privacy rule: NEVER store raw/unmasked prompts, response bodies, API keys, or PII.

CREATE TABLE IF NOT EXISTS request_audit_logs (
    id BIGSERIAL PRIMARY KEY,
    trace_id VARCHAR(64) NOT NULL,
    session_id_hash VARCHAR(32) NOT NULL,
    intent_category VARCHAR(64) NOT NULL,
    execution_source VARCHAR(64) NOT NULL,
    outcome VARCHAR(32) NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    pii_detected BOOLEAN NOT NULL DEFAULT FALSE,
    pii_types TEXT[] NOT NULL DEFAULT '{}',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    requires_action BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    reason_codes TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_request_audit_created_at
    ON request_audit_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_request_audit_trace_id
    ON request_audit_logs (trace_id);
CREATE INDEX IF NOT EXISTS idx_request_audit_category
    ON request_audit_logs (intent_category);
CREATE INDEX IF NOT EXISTS idx_request_audit_source
    ON request_audit_logs (execution_source);
CREATE INDEX IF NOT EXISTS idx_request_audit_outcome
    ON request_audit_logs (outcome);

CREATE TABLE IF NOT EXISTS dlq_audit_events (
    id BIGSERIAL PRIMARY KEY,
    task_id VARCHAR(80) NOT NULL,
    trace_id VARCHAR(64),
    category VARCHAR(64) NOT NULL,
    error_category VARCHAR(64) NOT NULL,
    action VARCHAR(32) NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    reasons TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dlq_audit_task_id
    ON dlq_audit_events (task_id);
CREATE INDEX IF NOT EXISTS idx_dlq_audit_created_at
    ON dlq_audit_events (created_at DESC);
