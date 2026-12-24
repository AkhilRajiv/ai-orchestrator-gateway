import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Sidebar } from "@/components/layout/Sidebar";
import { AuthProvider } from "@/components/auth/AuthContext";

// Page Imports
import CommandCenter from "@/pages/CommandCenter";
import Observability from "@/pages/Observability";
import Architecture from "@/pages/Architecture";
import DlqInspector from "@/pages/DlqInspector";
import LoginPage from "@/pages/LoginPage";
import AccountPage from "@/pages/AccountPage";

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="flex h-screen w-full bg-zinc-950 font-sans text-zinc-50 overflow-hidden">
          <Sidebar />

          <main className="flex-1 overflow-hidden relative">
            <Routes>
              <Route path="/" element={<CommandCenter />} />
              <Route path="/observability" element={<Observability />} />
              <Route path="/architecture" element={<Architecture />} />
              <Route path="/dlq" element={<DlqInspector />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/account" element={<AccountPage />} />
            </Routes>
          </main>
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
