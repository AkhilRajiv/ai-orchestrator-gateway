# ADR-002: Authoritative Data Ownership (PostgreSQL, Redis, Qdrant)

- **Status:** Approved (2026-12-23)
- **Scope:** All stateful backend components

## Context & Problem

The current prototype stores conversation memory, rate limits, circuit breakers, Celery jobs, and DLQ records in Redis, while `app/database.py` is an optional synchronous adapter opening a new TCP connection per query with no migrations. Recreating the old Redis container (which lacked a host bind mount) risked silent loss of DLQ records and active sessions.

## Options Considered

1. **Keep Redis as authoritative store for conversations/DLQ**
2. **PostgreSQL authoritative + Redis ephemeral + Qdrant derived vector index**
3. **External document store (MongoDB/DynamoDB) alongside Redis & Qdrant**

## Decision

Adopt **Option 2**:

| Store | Role | Durability | Can Be Wiped & Rebuilt? |
| :--- | :--- | :--- | :---: |
| **PostgreSQL** (async driver + pool + Alembic) | **Authoritative system of record:** users, tenants, memberships, API keys, sessions, invites, provider configs, routing policies, preferences, conversations, messages, usage records, audit events, terminal DLQ records | Durable (persistent volume + `pg_dump` backups) | **No** |
| **Redis** | **Ephemeral coordination & cache:** atomic Lua rate-limit buckets, per-provider circuit breakers, distributed concurrency caps, hot session-turn cache, Celery broker/results | Ephemeral / best-effort AOF | **Yes** |
| **Qdrant** | **Derived semantic index:** tenant-scoped semantic cache and RAG points with embedding model/version metadata | Rebuildable cache | **Yes** |

## Rationale

User conversations, API keys, usage metering, audit logs, and terminal DLQ items require ACID guarantees, indexing, cascading deletion, retention policies, and schema migrations (Alembic). Redis excels at sub-millisecond atomic counters and Lua scripts; Qdrant excels at filtered vector similarity. Assigning clear ownership eliminates split-brain bugs and silent restart data loss.

## Consequences & Trade-offs

- **Positive:** Safe container restarts, proper Alembic upgrades/rollbacks, accurate multi-tenant queries & usage reporting, non-blocking async I/O.
- **Negative:** PostgreSQL becomes a **required** core dependency for the V2 gateway (replacing today's optional adapter).
- **Mitigation:** Include pinned PostgreSQL in the default Docker Compose profile; degrade gracefully if Redis or Qdrant goes down (documented per-path fail-closed vs degrade rules).

## Reconsideration Conditions

Revisit Redis HA (Sentinel/Cluster) or read replicas for PostgreSQL only when single-node throughput/availability targets in Phase 7 cannot be met.
