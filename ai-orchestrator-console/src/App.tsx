import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Sidebar } from "@/components/layout/Sidebar";

// Page Imports
import CommandCenter from "@/pages/CommandCenter";
import Observability from "@/pages/Observability";
import Architecture from "@/pages/Architecture";
import DlqInspector from "@/pages/DlqInspector";

function App() {
  return (
    <BrowserRouter>
      {/* This is the Master Shell. 
        h-screen forces it to the exact height of the browser window.
        bg-zinc-950 forces the dark mode background globally.
      */}
      <div className="flex h-screen w-full bg-zinc-950 font-sans text-zinc-50 overflow-hidden">
        <Sidebar />
        
        {/* Main Content Area */}
        <main className="flex-1 overflow-hidden relative">
          <Routes>
            <Route path="/" element={<CommandCenter />} />
            <Route path="/observability" element={<Observability />} />
            <Route path="/architecture" element={<Architecture />} />
            <Route path="/dlq" element={<DlqInspector />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

export default App;