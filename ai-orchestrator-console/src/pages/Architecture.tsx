import {
  Activity,
  ArrowDown,
  Cloud,
  Cpu,
  Database,
  Layers,
  Network,
  ShieldCheck,
  Users,
  Workflow,
} from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function Architecture() {
  return (
    <div className="flex flex-col h-full w-full bg-zinc-950 p-6 overflow-auto text-zinc-100 font-sans gap-6">
      {/* Header Section */}
      <div className="flex flex-wrap justify-between items-center gap-3 pb-2">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-100">System Architecture</h2>
          <p className="text-sm text-zinc-500 mt-1">
            Universal AI Response Orchestrator Gateway (Hybrid Edition)
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[10px]">
            Implemented
          </Badge>
          <Badge className="bg-amber-500/10 text-amber-400 border-amber-500/20 text-[10px]">
            Optional / External Setup
          </Badge>
          <Badge variant="outline" className="bg-zinc-900 text-zinc-400 border-zinc-700">
            <Network className="w-3 h-3 mr-2" /> Current Topology
          </Badge>
        </div>
      </div>

      {/* Architecture Canvas */}
      <div className="flex-1 w-full max-w-5xl mx-auto flex flex-col items-center py-2 gap-1">
        {/* Tier 1: Client Layer */}
        <Badge className="mb-2 bg-blue-500/10 text-blue-400 border-blue-500/20 px-3 py-1">
          Tier 1: Client Gateway (React + Vite)
        </Badge>
        <Card className="w-full max-w-2xl border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardContent className="p-4 flex flex-wrap justify-around items-center gap-4 text-center">
            <div className="flex flex-col items-center gap-1">
              <Users className="h-5 w-5 text-blue-400" />
              <h3 className="font-semibold text-xs">Command Center</h3>
              <p className="text-[10px] text-zinc-500">POST /api/v1/chat</p>
            </div>
            <div className="flex flex-col items-center gap-1">
              <Activity className="h-5 w-5 text-emerald-400" />
              <h3 className="font-semibold text-xs">Observability</h3>
              <p className="text-[10px] text-zinc-500">GET /api/v1/observability/*</p>
            </div>
            <div className="flex flex-col items-center gap-1">
              <Workflow className="h-5 w-5 text-rose-400" />
              <h3 className="font-semibold text-xs">DLQ Inspector</h3>
              <p className="text-[10px] text-zinc-500">GET/POST/DELETE /api/v1/dlq</p>
            </div>
          </CardContent>
        </Card>

        <ArrowDown className="h-6 w-6 text-zinc-700 my-1" />

        {/* Tier 2: Gateway & Security */}
        <Badge className="mb-2 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 px-3 py-1">
          Tier 2: Defense, Privacy & Orchestration (FastAPI)
        </Badge>
        <Card className="w-full border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="pb-2 border-b border-zinc-800/80">
            <CardTitle className="text-sm font-semibold flex items-center justify-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              FastAPI Orchestrator (Port 8000)
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 grid grid-cols-1 md:grid-cols-4 gap-4 text-center">
            <div>
              <h4 className="text-xs font-semibold text-zinc-200">CORS & Rate Limit</h4>
              <p className="text-[10px] text-zinc-500 mt-1">CORS outermost • Redis IP counter • Exempt health/metrics/DLQ</p>
            </div>
            <div>
              <h4 className="text-xs font-semibold text-zinc-200">Input/Output Guardrails</h4>
              <p className="text-[10px] text-zinc-500 mt-1">Injection filter • Strict JSON schema • Fence stripping</p>
            </div>
            <div>
              <h4 className="text-xs font-semibold text-zinc-200">PII Detection & Masking</h4>
              <p className="text-[10px] text-zinc-500 mt-1">Email, card, SSN, phone • Privacy lock & cache bypass</p>
            </div>
            <div>
              <h4 className="text-xs font-semibold text-zinc-200">Intent & Confidence</h4>
              <p className="text-[10px] text-zinc-500 mt-1">MiniLM-L6-v2 taxonomy • NaN-safe tri-factor scoring</p>
            </div>
          </CardContent>
        </Card>

        <ArrowDown className="h-6 w-6 text-zinc-700 my-1" />

        {/* Tier 3: Cache, Memory, Queue */}
        <Badge className="mb-2 bg-amber-500/10 text-amber-400 border-amber-500/20 px-3 py-1">
          Tier 3: State, Semantic Cache & Async Auditing
        </Badge>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 w-full">
          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 flex flex-col items-center gap-1.5 text-center">
              <Layers className="h-5 w-5 text-rose-400" />
              <h3 className="font-semibold text-sm">Redis (Port 6379)</h3>
              <p className="text-[10px] text-zinc-500">
                Session history (latest turns), rate limit, atomic Lua circuit breaker, Celery broker & DLQ
              </p>
              <Badge className="mt-1 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[9px]">
                Implemented
              </Badge>
            </CardContent>
          </Card>

          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 flex flex-col items-center gap-1.5 text-center">
              <Database className="h-5 w-5 text-amber-400" />
              <h3 className="font-semibold text-sm">Qdrant (Port 6333)</h3>
              <p className="text-[10px] text-zinc-500">
                2-tier semantic cache (0.90 exact / 0.75 RAG) • Bypassed for PII prompts
              </p>
              <Badge className="mt-1 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[9px]">
                Implemented
              </Badge>
            </CardContent>
          </Card>

          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 flex flex-col items-center gap-1.5 text-center">
              <Workflow className="h-5 w-5 text-cyan-400" />
              <h3 className="font-semibold text-sm">Celery Worker & DLQ</h3>
              <p className="text-[10px] text-zinc-500">
                Async cache audit, W3C trace propagation, PII-safe DLQ retry & deletion
              </p>
              <Badge className="mt-1 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[9px]">
                Implemented
              </Badge>
            </CardContent>
          </Card>
        </div>

        <ArrowDown className="h-6 w-6 text-zinc-700 my-1" />

        {/* Tier 4: Hybrid Inference */}
        <Badge className="mb-2 bg-purple-500/10 text-purple-400 border-purple-500/20 px-3 py-1">
          Tier 4: Hybrid Inference Router
        </Badge>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full max-w-3xl">
          <Card className="border-purple-500/20 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 flex flex-col items-center gap-1.5 text-center">
              <Cpu className="h-5 w-5 text-purple-400" />
              <h3 className="font-semibold text-sm">Local Qwen2.5-1.5B-Instruct</h3>
              <p className="text-[10px] text-zinc-500">
                RTX 4050 (6GB VRAM) • Single-flight lock • BF16→FP32 logit extraction • PII privacy path
              </p>
              <Badge className="mt-1 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[9px]">
                Implemented
              </Badge>
            </CardContent>
          </Card>

          <Card className="border-amber-500/20 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 flex flex-col items-center gap-1.5 text-center">
              <Cloud className="h-5 w-5 text-blue-400" />
              <h3 className="font-semibold text-sm">Groq Cloud Fallback</h3>
              <p className="text-[10px] text-zinc-500">
                Load balance &amp; low-confidence offload • Atomic CLOSED/HALF-OPEN/OPEN breaker • llama-3.1-8b-instant returned 404; openai/gpt-oss-20b verified separately
              </p>
              <Badge className="mt-1 bg-amber-500/10 text-amber-400 border-amber-500/20 text-[9px]">
                Implemented (Model Config Required)
              </Badge>
            </CardContent>
          </Card>
        </div>

        <ArrowDown className="h-6 w-6 text-zinc-700 my-1" />

        {/* Tier 5: Observability & Optional Persistence */}
        <Badge className="mb-2 bg-zinc-800 text-zinc-300 border-zinc-700 px-3 py-1">
          Tier 5: Observability, Tracing &amp; Optional Audit DB
        </Badge>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 w-full">
          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 text-center space-y-1">
              <h3 className="font-semibold text-sm">Prometheus / Grafana / Alertmanager</h3>
              <p className="text-[10px] text-zinc-500">
                /metrics scrape • Provisioned dashboard • Alert rules mounted
              </p>
              <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/20 text-[9px]">
                Configured (Docker)
              </Badge>
            </CardContent>
          </Card>

          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 text-center space-y-1">
              <h3 className="font-semibold text-sm">OpenTelemetry Tracing</h3>
              <p className="text-[10px] text-zinc-500">
                SDK spans & Celery W3C propagation • OTLP exporter optional
              </p>
              <Badge className="bg-amber-500/10 text-amber-400 border-amber-500/20 text-[9px]">
                SDK Ready (Exporter Opt-In)
              </Badge>
            </CardContent>
          </Card>

          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardContent className="p-4 text-center space-y-1">
              <h3 className="font-semibold text-sm">PostgreSQL Audit Logs</h3>
              <p className="text-[10px] text-zinc-500">
                PII-free metadata schema &amp; adapter • Disabled by default (Optional)
              </p>
              <Badge className="bg-amber-500/10 text-amber-400 border-amber-500/20 text-[9px]">
                Disabled by Default (Optional)
              </Badge>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
