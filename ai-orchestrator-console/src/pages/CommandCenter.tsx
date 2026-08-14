import { useState, useEffect, useRef } from "react";
import { Send, CheckCircle2, Shield, Search, Zap, Database, Terminal, Loader2, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";

export default function CommandCenter() {
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  
  // Ref for Auto-Scrolling
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Load saved state
  const [telemetry, setTelemetry] = useState<any>(() => {
    const saved = sessionStorage.getItem("chatTelemetry");
    return saved ? JSON.parse(saved) : null;
  }); 

  const [messages, setMessages] = useState(() => {
    const saved = sessionStorage.getItem("chatMessages");
    return saved ? JSON.parse(saved) : [{ role: "system", content: "AI Orchestrator connected. Awaiting prompt." }];
  });

  // Save state on change
  useEffect(() => {
    sessionStorage.setItem("chatMessages", JSON.stringify(messages));
  }, [messages]);

  useEffect(() => {
    if (telemetry) {
      sessionStorage.setItem("chatTelemetry", JSON.stringify(telemetry));
    }
  }, [telemetry]);

  // Auto-scroll logic
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Clear Chat function
  const clearChat = () => {
    setMessages([{ role: "system", content: "AI Orchestrator connected. Awaiting prompt." }]);
    setTelemetry(null);
    sessionStorage.removeItem("chatMessages");
    sessionStorage.removeItem("chatTelemetry");
  };

  const handleSend = async () => {
    if (!input.trim() || isLoading) return;
    
    const userMessage = input;
    setInput("");
    setMessages(prev => [...prev, { role: "user", content: userMessage }]);
    
    setIsLoading(true);
    setTelemetry(null); 

    try {
      const response = await fetch("http://localhost:8000/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: userMessage, session_id: "demo-session-123" }),
      });
      
      if (!response.ok) throw new Error("HTTP Error");

      const data = await response.json();
      setMessages(prev => [...prev, { role: "system", content: data.response }]);
      setTelemetry(data.metadata);
      
    } catch (error) {
      setMessages(prev => [...prev, { role: "system", content: "ERROR: Connection failed. Is the Uvicorn backend running?" }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex h-full w-full bg-zinc-950 p-6 gap-6 overflow-hidden text-zinc-100 font-sans">
      
      {/* ================= LEFT PANEL ================= */}
      <Card className="w-[40%] flex flex-col border-zinc-800 bg-zinc-900/50 shadow-xl min-h-0">
        <CardHeader className="pb-3 border-b border-zinc-800/80 flex flex-row justify-between items-center shrink-0">
          <CardTitle className="text-sm font-semibold tracking-wide flex items-center gap-2">
            <Terminal className="h-4 w-4 text-emerald-400" />
            Prompt Interface
          </CardTitle>
          <Button variant="ghost" size="icon" onClick={clearChat} className="h-6 w-6 text-zinc-500 hover:text-rose-400 hover:bg-rose-400/10">
            <Trash2 className="h-4 w-4" />
          </Button>
        </CardHeader>
        
        {/* FIX: min-h-0 and strict overflow handling for the flex column */}
        <CardContent className="flex-1 flex flex-col p-4 min-h-0">
          
          {/* FIX: Replaced shadcn ScrollArea with strict tailwind scrolling container */}
          <div className="flex-1 overflow-y-auto pr-2 mb-4 space-y-4 custom-scrollbar">
            {messages.map((msg: any, i: number) => (
              <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`px-4 py-2.5 rounded-lg max-w-[85%] text-sm leading-relaxed ${
                  msg.role === 'user'
                    ? 'bg-emerald-500/10 text-emerald-100 border border-emerald-500/20'
                    : 'bg-zinc-800/50 text-zinc-300 border border-zinc-700/50'
                }`}>
                  {msg.content}
                </div>
              </div>
            ))}
            {/* Invisible div to anchor the auto-scroll */}
            <div ref={messagesEndRef} />
          </div>
          
          <div className="flex gap-2 shrink-0">
            <Input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSend()}
              placeholder="Enter prompt to test orchestration..."
              disabled={isLoading}
              className="bg-zinc-950 border-zinc-700 text-zinc-100 placeholder:text-zinc-500 focus-visible:ring-1 focus-visible:ring-emerald-500/50"
            />
            <Button onClick={handleSend} disabled={isLoading} className="bg-zinc-100 text-zinc-900 hover:bg-zinc-200 transition-colors w-12 shrink-0">
              {isLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* ================= RIGHT PANEL ================= */}
      <Card className="w-[60%] flex flex-col border-zinc-800 bg-zinc-900/50 shadow-xl min-h-0">
        <CardHeader className="pb-3 border-b border-zinc-800/80 flex flex-row justify-between items-center shrink-0">
          <CardTitle className="text-sm font-semibold tracking-wide flex items-center gap-2">
            <Zap className="h-4 w-4 text-blue-400" />
            Live Request Journey
          </CardTitle>
          <Badge variant="outline" className="text-[10px] uppercase tracking-wider border-zinc-700 text-zinc-400 font-mono">
            Trace: {telemetry?.trace_id || "Awaiting Request"}
          </Badge>
        </CardHeader>
        <CardContent className="flex-1 p-8 overflow-y-auto">
          
          <div className="space-y-8">
            
            {/* Step 1: PII Scanner */}
            <div className="flex items-start gap-5">
              <div className="mt-0.5 bg-zinc-800 p-2.5 rounded-lg border border-zinc-700/50 shadow-sm">
                <Shield className={`h-4 w-4 ${isLoading ? 'text-zinc-500 animate-pulse' : 'text-emerald-400'}`} />
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1.5">
                  <h4 className="text-sm font-medium text-zinc-200">PII Scanner</h4>
                  {isLoading ? (
                    <Badge className="bg-zinc-500/10 text-zinc-500 border-zinc-500/20 font-medium animate-pulse">Scanning...</Badge>
                  ) : telemetry ? (
                    <Badge className={telemetry.source === "local_rtx_4050_privacy_lock" ? "bg-rose-500/10 text-rose-400 border-rose-500/20 font-medium" : "bg-emerald-500/10 text-emerald-400 border-emerald-500/20 font-medium"}>
                      {telemetry.source === "local_rtx_4050_privacy_lock" ? "Violation Caught" : "Passed"}
                    </Badge>
                  ) : (
                    <Badge className="bg-zinc-800 text-zinc-500 border-zinc-700 font-medium">Standby</Badge>
                  )}
                </div>
                {/* FIX: Dynamic Truthful Subtext */}
                <p className="text-xs text-zinc-500 leading-relaxed">
                  {telemetry?.source === "local_rtx_4050_privacy_lock" 
                    ? "Sensitive data detected. Payload masked and circuit locked to local GPU." 
                    : "No sensitive financial or personal data detected in prompt payload."}
                </p>
              </div>
            </div>
            <Separator className="bg-zinc-800/60" />

            {/* Step 2: Intent Classification */}
            <div className="flex items-start gap-5">
              <div className="mt-0.5 bg-zinc-800 p-2.5 rounded-lg border border-zinc-700/50 shadow-sm">
                <Search className={`h-4 w-4 ${isLoading ? 'text-zinc-500 animate-pulse' : 'text-blue-400'}`} />
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1.5">
                  <h4 className="text-sm font-medium text-zinc-200">Intent Classification</h4>
                  {isLoading ? (
                    <Badge className="bg-zinc-500/10 text-zinc-500 border-zinc-500/20 font-medium animate-pulse">Computing...</Badge>
                  ) : telemetry ? (
                    <Badge className="bg-blue-500/10 text-blue-400 border-blue-500/20 font-medium">{telemetry.intent_category}</Badge>
                  ) : (
                    <Badge className="bg-zinc-800 text-zinc-500 border-zinc-700 font-medium">Standby</Badge>
                  )}
                </div>
                <p className="text-xs text-zinc-500 leading-relaxed">FastAPI categorized intent using lightweight embedding similarity.</p>
              </div>
            </div>
            <Separator className="bg-zinc-800/60" />

            {/* Step 3: Cache Lookup */}
            <div className="flex items-start gap-5">
              <div className="mt-0.5 bg-zinc-800 p-2.5 rounded-lg border border-zinc-700/50 shadow-sm">
                <Database className={`h-4 w-4 ${isLoading ? 'text-zinc-500 animate-pulse' : 'text-amber-400'}`} />
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1.5">
                  <h4 className="text-sm font-medium text-zinc-200">Qdrant Vector Cache</h4>
                  {isLoading ? (
                    <Badge className="bg-zinc-500/10 text-zinc-500 border-zinc-500/20 font-medium animate-pulse">Querying...</Badge>
                  ) : telemetry ? (
                    <Badge className={telemetry.cache_hit ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" : "bg-amber-500/10 text-amber-400 border-amber-500/20 font-medium"}>
                      {telemetry.cache_hit ? "Cache Hit" : "Cache Miss"}
                    </Badge>
                  ) : (
                    <Badge className="bg-zinc-800 text-zinc-500 border-zinc-700 font-medium">Standby</Badge>
                  )}
                </div>
                <p className="text-xs text-zinc-500 leading-relaxed">Threshold 0.90 required. Proceeding to orchestration.</p>
              </div>
            </div>
            <Separator className="bg-zinc-800/60" />

            {/* Step 4: Model Router */}
            <div className="flex items-start gap-5">
              <div className="mt-0.5 bg-zinc-800 p-2.5 rounded-lg border border-zinc-700/50 shadow-sm">
                <Zap className={`h-4 w-4 ${isLoading ? 'text-zinc-500 animate-pulse' : 'text-purple-400'}`} />
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1.5">
                  <h4 className="text-sm font-medium text-zinc-200">Router Decision</h4>
                  {isLoading ? (
                    <Badge className="bg-zinc-500/10 text-zinc-500 border-zinc-500/20 font-medium animate-pulse">Routing...</Badge>
                  ) : telemetry ? (
                    <Badge className="bg-purple-500/10 text-purple-400 border-purple-500/20 font-medium">{telemetry.source}</Badge>
                  ) : (
                    <Badge className="bg-zinc-800 text-zinc-500 border-zinc-700 font-medium">Standby</Badge>
                  )}
                </div>
                <p className="text-xs text-zinc-500 leading-relaxed">Hardware accelerated path selected to minimize latency.</p>
              </div>
            </div>
            <Separator className="bg-zinc-800/60" />

            {/* Step 5: Background Audit */}
            <div className="flex items-start gap-5">
              <div className="mt-0.5 bg-zinc-800 p-2.5 rounded-lg border border-zinc-700/50 shadow-sm">
                <CheckCircle2 className={`h-4 w-4 ${isLoading ? 'text-zinc-500 animate-pulse' : 'text-zinc-400'}`} />
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1.5">
                  <h4 className="text-sm font-medium text-zinc-200">Background Audit</h4>
                  {isLoading ? (
                    <Badge className="bg-zinc-500/10 text-zinc-500 border-zinc-500/20 font-medium animate-pulse">Pending</Badge>
                  ) : telemetry ? (
                    <Badge className="bg-zinc-500/10 text-zinc-400 border-zinc-500/20 font-medium">Saved</Badge>
                  ) : (
                    <Badge className="bg-zinc-800 text-zinc-500 border-zinc-700 font-medium">Standby</Badge>
                  )}
                </div>
                <p className="text-xs text-zinc-500 leading-relaxed">Telemetry metrics asynchronously pushed to audit queue.</p>
              </div>
            </div>

          </div>
        </CardContent>
      </Card>
    </div>
  );
}