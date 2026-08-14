import { Server, Database, Cpu, ShieldCheck, ArrowDown, Users, Zap, Network, Layers } from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";

export default function Architecture() {
  return (
    <div className="flex flex-col h-full w-full bg-zinc-950 p-6 overflow-auto text-zinc-100 font-sans gap-6">
      
      {/* Header Section */}
      <div className="flex justify-between items-center pb-2">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-100">System Architecture</h2>
          <p className="text-sm text-zinc-500 mt-1">Universal AI Response Orchestrator Gateway (Hybrid Edition)</p>
        </div>
        <Badge variant="outline" className="bg-zinc-900 text-zinc-400 border-zinc-700">
          <Network className="w-3 h-3 mr-2" /> Live Topology
        </Badge>
      </div>

      {/* Architecture Canvas */}
      <div className="flex-1 w-full max-w-4xl mx-auto flex flex-col items-center py-4">
        
        {/* Tier 1: Client Layer */}
        <div className="flex flex-col items-center w-full">
          <Badge className="mb-3 bg-blue-500/10 text-blue-400 border-blue-500/20 px-3 py-1">Tier 1: Client Request</Badge>
          <Card className="w-64 border-zinc-800 bg-zinc-900/50 shadow-lg text-center">
            <CardContent className="p-4 flex flex-col items-center gap-2">
              <Users className="h-6 w-6 text-zinc-400" />
              <h3 className="font-semibold text-sm">React Frontend (Port 5173)</h3>
              <p className="text-[10px] text-zinc-500">JSON Payload over HTTP</p>
            </CardContent>
          </Card>
          
          <ArrowDown className="h-8 w-8 text-zinc-700 my-2 animate-pulse" />
        </div>

        {/* Tier 2: Gateway & Security */}
        <div className="flex flex-col items-center w-full">
          <Badge className="mb-3 bg-emerald-500/10 text-emerald-400 border-emerald-500/20 px-3 py-1">Tier 2: Gateway & Defense</Badge>
          <Card className="w-full border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardHeader className="pb-2 border-b border-zinc-800/80">
              <CardTitle className="text-sm font-semibold flex items-center justify-center gap-2">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                FastAPI Orchestrator (Port 8000)
              </CardTitle>
            </CardHeader>
            <CardContent className="p-4 flex justify-around items-start gap-4">
              <div className="text-center flex-1">
                <div className="h-8 w-8 mx-auto bg-zinc-800 rounded-lg flex items-center justify-center mb-2 border border-zinc-700/50">1</div>
                <h4 className="text-xs font-semibold text-zinc-300">CORS & Rate Limit</h4>
                <p className="text-[10px] text-zinc-500 mt-1">Redis IP Tracking</p>
              </div>
              <div className="text-center flex-1">
                <div className="h-8 w-8 mx-auto bg-zinc-800 rounded-lg flex items-center justify-center mb-2 border border-zinc-700/50">2</div>
                <h4 className="text-xs font-semibold text-zinc-300">PII Masking</h4>
                <p className="text-[10px] text-zinc-500 mt-1">Regex & NLP Scrubbing</p>
              </div>
              <div className="text-center flex-1">
                <div className="h-8 w-8 mx-auto bg-zinc-800 rounded-lg flex items-center justify-center mb-2 border border-zinc-700/50">3</div>
                <h4 className="text-xs font-semibold text-zinc-300">Intent Classifier</h4>
                <p className="text-[10px] text-zinc-500 mt-1">Embedding Routing</p>
              </div>
            </CardContent>
          </Card>
          
          <ArrowDown className="h-8 w-8 text-zinc-700 my-2 animate-pulse" />
        </div>

        {/* Tier 3: Memory & Cache (Split Layout) */}
        <div className="flex flex-col items-center w-full">
          <Badge className="mb-3 bg-amber-500/10 text-amber-400 border-amber-500/20 px-3 py-1">Tier 3: Cache & Context</Badge>
          <div className="flex gap-6 w-full justify-center">
            
            {/* Redis */}
            <Card className="w-64 border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardContent className="p-4 flex flex-col items-center gap-2 text-center">
                <Layers className="h-6 w-6 text-rose-400" />
                <h3 className="font-semibold text-sm">Redis Store</h3>
                <p className="text-[10px] text-zinc-500">Session Memory & Dead Letter Queue</p>
              </CardContent>
            </Card>

            {/* Qdrant */}
            <Card className="w-64 border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardContent className="p-4 flex flex-col items-center gap-2 text-center">
                <Database className="h-6 w-6 text-amber-400" />
                <h3 className="font-semibold text-sm">Qdrant Vector DB</h3>
                <p className="text-[10px] text-zinc-500">Semantic Cache & RAG Context</p>
              </CardContent>
            </Card>

          </div>
          
          <ArrowDown className="h-8 w-8 text-zinc-700 my-2 animate-pulse" />
        </div>

        {/* Tier 4: Execution */}
        <div className="flex flex-col items-center w-full">
          <Badge className="mb-3 bg-purple-500/10 text-purple-400 border-purple-500/20 px-3 py-1">Tier 4: Compute Engine</Badge>
          <Card className="w-full max-w-md border-zinc-800 bg-zinc-900/50 shadow-lg shadow-purple-500/5 border-purple-500/20">
            <CardHeader className="pb-2 border-b border-zinc-800/80">
              <CardTitle className="text-sm font-semibold flex items-center justify-center gap-2">
                <Cpu className="h-4 w-4 text-purple-400" />
                Local Inference Engine
              </CardTitle>
            </CardHeader>
            <CardContent className="p-4 text-center">
              <div className="flex justify-center items-center gap-3 mb-2">
                <Badge className="bg-zinc-800 text-zinc-300 border-zinc-700">NVIDIA RTX 4050</Badge>
                <Badge className="bg-zinc-800 text-zinc-300 border-zinc-700">6GB VRAM</Badge>
              </div>
              <p className="text-xs text-zinc-400 mt-3 leading-relaxed">
                Executes the final prompt context protected by the GPU Semaphore limit. 
                Outputs are validated via Guardrail schema before return.
              </p>
            </CardContent>
          </Card>
        </div>

      </div>
    </div>
  );
}