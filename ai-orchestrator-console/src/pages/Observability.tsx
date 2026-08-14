import { Activity, Cpu, Database, ShieldAlert, Zap, Server } from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";

export default function Observability() {
  return (
    <div className="flex flex-col h-full w-full bg-zinc-950 p-6 overflow-auto text-zinc-100 font-sans gap-6">
      
      {/* Header Section */}
      <div className="flex justify-between items-center pb-2">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-100">System Observability</h2>
          <p className="text-sm text-zinc-500 mt-1">Live metrics from FastAPI Prometheus Instrumentator</p>
        </div>
        <div className="flex items-center gap-3">
          <span className="flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-2 w-2 rounded-full bg-emerald-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
          </span>
          <span className="text-xs font-medium text-emerald-400 tracking-wider uppercase">Systems Nominal</span>
        </div>
      </div>

      {/* Top Row: Core Metrics (The 4 Pillars) */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        
        {/* Metric 1: GPU Saturation */}
        <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-zinc-400">GPU VRAM (RTX 4050)</CardTitle>
            <Cpu className="h-4 w-4 text-purple-400" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-zinc-100">4.2 GB <span className="text-sm text-zinc-500 font-normal">/ 6.0 GB</span></div>
            <div className="mt-3 h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden">
              <div className="h-full bg-purple-500 w-[70%]" />
            </div>
            <p className="text-xs text-zinc-500 mt-2">70% Saturation • Semaphore Locked</p>
          </CardContent>
        </Card>

        {/* Metric 2: Vector Cache */}
        <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-zinc-400">Qdrant Cache Hit Rate</CardTitle>
            <Database className="h-4 w-4 text-amber-400" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-zinc-100">68.4%</div>
            <div className="mt-3 h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden">
              <div className="h-full bg-amber-500 w-[68.4%]" />
            </div>
            <p className="text-xs text-zinc-500 mt-2">Threshold: 0.90 • Offloading GPU</p>
          </CardContent>
        </Card>

        {/* Metric 3: Latency */}
        <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-zinc-400">Gateway Latency</CardTitle>
            <Activity className="h-4 w-4 text-blue-400" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-zinc-100">245 <span className="text-sm text-zinc-500 font-normal">ms</span></div>
            <div className="mt-3 h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden flex">
              <div className="h-full bg-blue-400 w-[40%]" />
              <div className="h-full bg-blue-600 w-[60%]" />
            </div>
            <p className="text-xs text-zinc-500 mt-2">P95: 310ms • Inference + RAG</p>
          </CardContent>
        </Card>

        {/* Metric 4: Dead Letter Queue */}
        <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-zinc-400">Redis DLQ Size</CardTitle>
            <ShieldAlert className="h-4 w-4 text-rose-400" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-zinc-100">3 <span className="text-sm text-zinc-500 font-normal">events</span></div>
            <div className="mt-3 flex gap-1">
              <Badge variant="outline" className="text-[10px] bg-rose-500/10 text-rose-400 border-rose-500/20">Timeout</Badge>
              <Badge variant="outline" className="text-[10px] bg-rose-500/10 text-rose-400 border-rose-500/20">Guardrail</Badge>
            </div>
            <p className="text-xs text-zinc-500 mt-2">Pending Celery audit retry</p>
          </CardContent>
        </Card>
      </div>

      {/* Bottom Row: Server Health & Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 mt-2">
        
        {/* Node Health */}
        <Card className="col-span-1 border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="pb-4 border-b border-zinc-800/80">
            <CardTitle className="text-sm font-semibold flex items-center gap-2">
              <Server className="h-4 w-4 text-zinc-400" />
              Node Health Matrix
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-4 space-y-4">
            <div className="flex justify-between items-center">
              <span className="text-sm text-zinc-400">FastAPI Gateway</span>
              <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/20">Online</Badge>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-sm text-zinc-400">Redis Memory Store</span>
              <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/20">Online</Badge>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-sm text-zinc-400">Qdrant Vector DB</span>
              <Badge className="bg-emerald-500/10 text-emerald-400 border-emerald-500/20">Online</Badge>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-sm text-zinc-400">Local Inference Engine</span>
              <Badge className="bg-purple-500/10 text-purple-400 border-purple-500/20">Active (RTX)</Badge>
            </div>
          </CardContent>
        </Card>

        {/* Live Traffic Stream */}
        <Card className="col-span-1 lg:col-span-2 border-zinc-800 bg-zinc-900/50 shadow-lg">
          <CardHeader className="pb-4 border-b border-zinc-800/80">
            <CardTitle className="text-sm font-semibold flex items-center gap-2">
              <Zap className="h-4 w-4 text-amber-400" />
              Recent Gateway Traces
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-0 px-0 overflow-hidden">
            <div className="divide-y divide-zinc-800/60">
              
              {/* Log 1 */}
              <div className="flex items-center justify-between p-4 hover:bg-zinc-800/20 transition-colors">
                <div className="flex items-center gap-4">
                  <Badge variant="outline" className="font-mono text-[10px] text-zinc-500 border-zinc-700">req_938v2a</Badge>
                  <span className="text-sm text-zinc-300">Prompt injection check passed. Routing to Local LLM.</span>
                </div>
                <span className="text-xs text-zinc-500">Just now</span>
              </div>

              {/* Log 2 */}
              <div className="flex items-center justify-between p-4 hover:bg-zinc-800/20 transition-colors">
                <div className="flex items-center gap-4">
                  <Badge variant="outline" className="font-mono text-[10px] text-zinc-500 border-zinc-700">req_772c9f</Badge>
                  <span className="text-sm text-zinc-300">Exact cache match found (0.94). Bypassed GPU.</span>
                </div>
                <span className="text-xs text-zinc-500">2 min ago</span>
              </div>

              {/* Log 3 */}
              <div className="flex items-center justify-between p-4 hover:bg-zinc-800/20 transition-colors">
                <div className="flex items-center gap-4">
                  <Badge variant="outline" className="font-mono text-[10px] border-rose-500/30 text-rose-400 bg-rose-500/10">req_441x8b</Badge>
                  <span className="text-sm text-zinc-300">Guardrail Intercept: Blocked PII payload. Sent to DLQ.</span>
                </div>
                <span className="text-xs text-zinc-500">15 min ago</span>
              </div>

            </div>
          </CardContent>
        </Card>

      </div>
    </div>
  );
}