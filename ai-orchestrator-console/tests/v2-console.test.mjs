/**
 * Phase 4.1 Frontend V2 integration tests (Node built-in node:test — zero extra packages).
 * Transpiles real src/lib/auth.ts and src/lib/v1.ts modules in-memory with the project's
 * installed TypeScript compiler and verifies all 10 required scenarios.
 */
import assert from "node:assert/strict";
import { describe, it, before, after, afterEach } from "node:test";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";

const ROOT = path.resolve(import.meta.dirname, "..");

function transpileSrcFile(relPath, outPath, replacements = []) {
  let code = fs.readFileSync(path.join(ROOT, relPath), "utf8");
  for (const [from, to] of replacements) {
    code = code.replaceAll(from, to);
  }
  const result = ts.transpileModule(code, {
    compilerOptions: {
      module: ts.ModuleKind.ESNext,
      target: ts.ScriptTarget.ES2022,
      strict: true,
    },
  });
  fs.writeFileSync(outPath, result.outputText, "utf8");
}

function makeJsonResponse(status, body) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeSseStreamResponse(chunks, status = 200) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const ch of chunks) {
        controller.enqueue(encoder.encode(ch));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("Phase 4.1 Frontend V2 Auth, CSRF, /v1 Streaming & API Keys", () => {
  let authMod;
  let v1Mod;
  let tmpDir;
  const origFetch = globalThis.fetch;

  before(async () => {
    tmpDir = fs.mkdtempSync(path.join(ROOT, ".tmp-fe-test-"));
    fs.writeFileSync(
      path.join(tmpDir, "api.mjs"),
      'export const API_BASE_URL = "http://localhost:8000";\n',
      "utf8"
    );
    transpileSrcFile("src/lib/auth.ts", path.join(tmpDir, "auth.mjs"), [
      ['"@/lib/api"', '"./api.mjs"'],
    ]);
    transpileSrcFile("src/lib/v1.ts", path.join(tmpDir, "v1.mjs"), [
      ['"@/lib/auth"', '"./auth.mjs"'],
    ]);
    authMod = await import(pathToFileURL(path.join(tmpDir, "auth.mjs")).href);
    v1Mod = await import(pathToFileURL(path.join(tmpDir, "v1.mjs")).href);
  });

  after(() => {
    if (tmpDir && fs.existsSync(tmpDir)) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  afterEach(() => {
    globalThis.fetch = origFetch;
    authMod.setCsrfToken(null);
    authMod.setOnUnauthorized(null);
  });

  it("1. login stores CSRF in memory only and logout clears it using credentials include", async () => {
    const calls = [];
    globalThis.fetch = async (url, init) => {
      calls.push({ url, init });
      if (url.endsWith("/api/v1/auth/login")) {
        return makeJsonResponse(200, {
          user_id: "u1",
          email: "dev@example.com",
          display_name: "Dev",
          is_platform_admin: false,
          tenant_id: "t1",
          tenant_name: "Dev WS",
          tenant_slug: "dev-ws",
          tenant_type: "personal",
          role: "owner",
          auth_type: "session",
          scopes: ["chat:invoke", "models:read"],
          csrf_token: "csrf-mem-token-123",
        });
      }
      return new Response(null, { status: 204 });
    };

    const user = await authMod.loginWithPassword("dev@example.com", "strong-password-123");
    assert.equal(user.email, "dev@example.com");
    assert.equal(authMod.getCsrfToken(), "csrf-mem-token-123");
    assert.equal(calls[0].init.credentials, "include");

    await authMod.logoutSession();
    assert.equal(authMod.getCsrfToken(), null);
    assert.equal(new Headers(calls[1].init.headers).get("X-CSRF-Token"), "csrf-mem-token-123");
  });

  it("2. protected route component & app routes wire /dashboard, /playground, /keys, /account", () => {
    const appSrc = fs.readFileSync(path.join(ROOT, "src/App.tsx"), "utf8");
    const protectedSrc = fs.readFileSync(
      path.join(ROOT, "src/components/auth/ProtectedRoute.tsx"),
      "utf8"
    );
    for (const route of ["/dashboard", "/playground", "/keys", "/account"]) {
      assert.match(appSrc, new RegExp(`path="${route}"[\\s\\S]*?<ProtectedRoute>`));
    }
    assert.match(protectedSrc, /Navigate[\s\S]*to="\/login"/);
    assert.match(protectedSrc, /expired:\s*sessionExpired/);
  });

  it("3. session expiration (401) clears CSRF and triggers onUnauthorized callback", async () => {
    let expiredFired = false;
    authMod.setCsrfToken("active-csrf");
    authMod.setOnUnauthorized(() => {
      expiredFired = true;
    });
    globalThis.fetch = async () =>
      makeJsonResponse(401, { error: { code: "invalid_credentials", message: "Expired" } });

    await assert.rejects(
      () => authMod.fetchApiKeys(),
      (err) => err instanceof authMod.ApiError && err.status === 401 && err.message === "Expired"
    );
    assert.equal(expiredFired, true);
    assert.equal(authMod.getCsrfToken(), null);
  });

  it("4. CSRF header is attached to mutations and omitted on GET requests", async () => {
    const seen = [];
    authMod.setCsrfToken("csrf-xyz");
    globalThis.fetch = async (_url, init) => {
      seen.push({
        method: init.method || "GET",
        csrf: new Headers(init.headers).get("X-CSRF-Token"),
      });
      return makeJsonResponse(200, []);
    };

    await authMod.authFetch("/api/v1/keys", { method: "GET" });
    await authMod.authFetch("/api/v1/keys", { method: "POST", body: JSON.stringify({}) });
    await authMod.authFetch("/api/v1/keys/k1", { method: "DELETE" });

    assert.equal(seen[0].csrf, null);
    assert.equal(seen[1].csrf, "csrf-xyz");
    assert.equal(seen[2].csrf, "csrf-xyz");
  });

  it("5. fetchV1Models returns list, empty array, and throws ApiError on failure", async () => {
    globalThis.fetch = async () =>
      makeJsonResponse(200, {
        object: "list",
        data: [{ id: "m1", object: "model", created: 0, owned_by: "mock_p" }],
      });
    const models = await v1Mod.fetchV1Models();
    assert.equal(models.length, 1);
    assert.equal(models[0].id, "m1");

    globalThis.fetch = async () => makeJsonResponse(200, { object: "list", data: [] });
    assert.deepEqual(await v1Mod.fetchV1Models(), []);

    globalThis.fetch = async () =>
      makeJsonResponse(403, { error: { code: "insufficient_scope", message: "No scope" } });
    await assert.rejects(
      () => v1Mod.fetchV1Models(),
      (err) => err.status === 403 && err.code === "insufficient_scope"
    );
  });

  it("6. sendChatCompletion returns response and preserves null cost when unpriced", async () => {
    globalThis.fetch = async (_url, init) => {
      const body = JSON.parse(init.body);
      assert.equal(body.stream, false);
      return makeJsonResponse(200, {
        id: "chatcmpl-1",
        object: "chat.completion",
        created: 1,
        model: "m1",
        choices: [{ index: 0, message: { role: "assistant", content: "Hello!" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14, estimated_cost_usd: null },
        x_gateway: { provider: "mock_p", model: "m1", cache_hit: false, latency_ms: 12 },
      });
    };

    const res = await v1Mod.sendChatCompletion({
      model: "m1",
      messages: [{ role: "user", content: "hi" }],
    });
    assert.equal(res.choices[0].message.content, "Hello!");
    assert.equal(res.usage.estimated_cost_usd, null);
    assert.equal(res.x_gateway.cache_hit, false);
  });

  it("7. streamChatCompletion parses chunked SSE deltas, meta, usage, and [DONE]", async () => {
    globalThis.fetch = async () =>
      makeSseStreamResponse([
        ": keep-alive\n\n",
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"content":"lo!"}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7},"x_gateway":{"provider":"mock_s","latency_ms":20,"ttft_ms":5}}\n\n',
        "data: [DONE]\n\n",
      ]);

    let out = "";
    let doneCalled = false;
    let errMsg = null;
    let seenMeta = null;
    let seenUsage = null;
    await v1Mod.streamChatCompletion(
      { messages: [{ role: "user", content: "hi" }] },
      {
        onDelta: (d) => {
          out += d;
        },
        onMeta: (m, u) => {
          seenMeta = m;
          seenUsage = u;
        },
        onDone: () => {
          doneCalled = true;
        },
        onError: (m) => {
          errMsg = m;
        },
      }
    );

    assert.equal(out, "Hello!");
    assert.equal(doneCalled, true);
    assert.equal(errMsg, null);
    assert.equal(seenMeta.ttft_ms, 5);
    assert.equal(seenUsage.total_tokens, 7);
  });

  it("8. streaming interruption (missing [DONE]) and mid-stream error fail explicitly", async () => {
    // Missing [DONE]
    globalThis.fetch = async () =>
      makeSseStreamResponse([
        'data: {"choices":[{"index":0,"delta":{"content":"part"}}]}\n\n',
      ]);
    let done1 = false;
    let errCode1 = null;
    await v1Mod.streamChatCompletion(
      { messages: [{ role: "user", content: "hi" }] },
      {
        onDelta: () => {},
        onDone: () => {
          done1 = true;
        },
        onError: (_m, c) => {
          errCode1 = c;
        },
      }
    );
    assert.equal(done1, false);
    assert.equal(errCode1, "incomplete_stream");

    // Mid-stream error frame
    globalThis.fetch = async () =>
      makeSseStreamResponse([
        'data: {"choices":[{"index":0,"delta":{"content":"part"}}]}\n\n',
        'data: {"error":{"code":"unavailable","message":"Provider dropped"}}\n\n',
      ]);
    let done2 = false;
    let errMsg2 = null;
    await v1Mod.streamChatCompletion(
      { messages: [{ role: "user", content: "hi" }] },
      {
        onDelta: () => {},
        onDone: () => {
          done2 = true;
        },
        onError: (m) => {
          errMsg2 = m;
        },
      }
    );
    assert.equal(done2, false);
    assert.equal(errMsg2, "Provider dropped");

    // User abort
    const ac = new AbortController();
    globalThis.fetch = async () => {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    };
    let abortCode = null;
    await v1Mod.streamChatCompletion(
      { messages: [{ role: "user", content: "hi" }] },
      {
        signal: ac.signal,
        onDelta: () => {},
        onDone: () => {},
        onError: (_m, c) => {
          abortCode = c;
        },
      }
    );
    assert.equal(abortCode, "cancelled");
  });

  it("9. createApiKey and revokeApiKey send CSRF token and return one-time plaintext key", async () => {
    const reqs = [];
    authMod.setCsrfToken("csrf-key-ops");
    globalThis.fetch = async (url, init) => {
      reqs.push({ url, method: init.method, csrf: new Headers(init.headers).get("X-CSRF-Token") });
      if (init.method === "POST") {
        return makeJsonResponse(201, {
          id: "k1",
          tenant_id: "t1",
          label: "cli",
          key_prefix: "aog_test_abcd",
          scopes: ["chat:invoke"],
          rpm_override: null,
          expires_at: null,
          last_used_at: null,
          revoked_at: null,
          created_at: "2026-12-25T00:00:00Z",
          api_key: "aog_test_abcd_secretvalue",
        });
      }
      return makeJsonResponse(200, {
        id: "k1",
        tenant_id: "t1",
        label: "cli",
        key_prefix: "aog_test_abcd",
        scopes: ["chat:invoke"],
        rpm_override: null,
        expires_at: null,
        last_used_at: null,
        revoked_at: "2026-12-25T00:01:00Z",
        created_at: "2026-12-25T00:00:00Z",
      });
    };

    const created = await authMod.createApiKey({ label: "cli", scopes: ["chat:invoke"] });
    assert.equal(created.api_key, "aog_test_abcd_secretvalue");
    assert.equal(reqs[0].csrf, "csrf-key-ops");

    const revoked = await authMod.revokeApiKey("k1");
    assert.ok(revoked.revoked_at);
    assert.equal(reqs[1].method, "DELETE");
    assert.equal(reqs[1].csrf, "csrf-key-ops");
  });

  it("10. UI pages render zero localStorage persistence for secrets and handle N/A honestly", () => {
    const playgroundSrc = fs.readFileSync(path.join(ROOT, "src/pages/PlaygroundPage.tsx"), "utf8");
    const keysSrc = fs.readFileSync(path.join(ROOT, "src/pages/ApiKeysPage.tsx"), "utf8");
    const dashSrc = fs.readFileSync(path.join(ROOT, "src/pages/DashboardPage.tsx"), "utf8");
    const authSrc = fs.readFileSync(path.join(ROOT, "src/lib/auth.ts"), "utf8");

    for (const src of [playgroundSrc, keysSrc, dashSrc, authSrc]) {
      assert.doesNotMatch(src, /\blocalStorage\s*\./);
      assert.doesNotMatch(src, /\bsessionStorage\s*\./);
    }
    assert.match(playgroundSrc, /"N\/A"/);
    assert.match(playgroundSrc, /Stop/);
    assert.match(keysSrc, /Shown Once/);
    assert.match(dashSrc, /no fabricated metrics/i);
  });
});
