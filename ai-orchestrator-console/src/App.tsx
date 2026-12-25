import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Sidebar } from "@/components/layout/Sidebar";
import { AuthProvider } from "@/components/auth/AuthContext";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";

// Page Imports
import CommandCenter from "@/pages/CommandCenter";
import Observability from "@/pages/Observability";
import Architecture from "@/pages/Architecture";
import DlqInspector from "@/pages/DlqInspector";
import LoginPage from "@/pages/LoginPage";
import AccountPage from "@/pages/AccountPage";
import DashboardPage from "@/pages/DashboardPage";
import PlaygroundPage from "@/pages/PlaygroundPage";
import ApiKeysPage from "@/pages/ApiKeysPage";

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="flex h-screen w-full flex-col bg-zinc-950 font-sans text-zinc-50 overflow-hidden md:flex-row">
          <Sidebar />

          <main className="flex-1 overflow-hidden relative min-h-0">
            <Routes>
              <Route path="/" element={<CommandCenter />} />
              <Route path="/observability" element={<Observability />} />
              <Route path="/architecture" element={<Architecture />} />
              <Route path="/dlq" element={<DlqInspector />} />
              <Route path="/login" element={<LoginPage />} />
              <Route
                path="/dashboard"
                element={
                  <ProtectedRoute>
                    <DashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/playground"
                element={
                  <ProtectedRoute>
                    <PlaygroundPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/keys"
                element={
                  <ProtectedRoute>
                    <ApiKeysPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/account"
                element={
                  <ProtectedRoute>
                    <AccountPage />
                  </ProtectedRoute>
                }
              />
            </Routes>
          </main>
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
