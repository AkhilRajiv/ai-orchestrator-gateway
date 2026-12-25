import { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  KeyRound,
  LayoutDashboard,
  LogIn,
  Menu,
  MessageSquare,
  Network,
  ShieldAlert,
  Terminal,
  User,
  X,
} from "lucide-react";
import { useAuth } from "@/components/auth/AuthContext";

export function Sidebar() {
  const { user } = useAuth();
  const [mobileOpen, setMobileOpen] = useState(false);

  const links = [
    { name: "Dashboard", path: "/dashboard", icon: LayoutDashboard },
    { name: "Playground", path: "/playground", icon: MessageSquare },
    { name: "API Keys", path: "/keys", icon: KeyRound },
    { name: "Command Center", path: "/", icon: Terminal },
    { name: "Observability", path: "/observability", icon: Activity },
    { name: "Architecture", path: "/architecture", icon: Network },
    { name: "DLQ Inspector", path: "/dlq", icon: ShieldAlert },
  ];

  const navContent = (
    <>
      <nav className="flex-1 space-y-1">
        {links.map((link) => {
          const Icon = link.icon;
          return (
            <NavLink
              key={link.name}
              to={link.path}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-100"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              {link.name}
            </NavLink>
          );
        })}
      </nav>

      <div className="mt-4 border-t border-zinc-800/80 pt-3">
        <NavLink
          to={user ? "/account" : "/login"}
          onClick={() => setMobileOpen(false)}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
              isActive
                ? "bg-zinc-800 text-zinc-100"
                : "text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-100"
            }`
          }
        >
          {user ? (
            <User className="h-4 w-4 shrink-0 text-emerald-400" />
          ) : (
            <LogIn className="h-4 w-4 shrink-0" />
          )}
          <span className="truncate">{user ? user.display_name : "Sign In"}</span>
        </NavLink>
      </div>
    </>
  );

  return (
    <>
      {/* Mobile Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-950 px-4 py-3 md:hidden">
        <div>
          <h1 className="text-sm font-bold tracking-wider text-zinc-100">AI ORCHESTRATOR</h1>
          <p className="text-[11px] text-zinc-500">Gateway v4.1.0</p>
        </div>
        <button
          type="button"
          aria-label="Toggle navigation menu"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="rounded-md border border-zinc-800 p-1.5 text-zinc-300 hover:bg-zinc-800"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="flex flex-col border-b border-zinc-800 bg-zinc-950 p-4 md:hidden">
          {navContent}
        </div>
      )}

      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-zinc-800 bg-zinc-950/50 p-4 md:flex">
        <div className="mb-8 px-2">
          <h1 className="text-sm font-bold tracking-wider text-zinc-100">AI ORCHESTRATOR</h1>
          <p className="text-xs text-zinc-500">Gateway v4.1.0</p>
        </div>
        {navContent}
      </aside>
    </>
  );
}
