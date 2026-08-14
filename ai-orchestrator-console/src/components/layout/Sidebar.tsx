import { NavLink } from "react-router-dom";
import { Terminal, Activity, Network, ShieldAlert } from "lucide-react";

export function Sidebar() {
  const links = [
    { name: "Command Center", path: "/", icon: Terminal },
    { name: "Observability", path: "/observability", icon: Activity },
    { name: "Architecture", path: "/architecture", icon: Network },
    { name: "DLQ Inspector", path: "/dlq", icon: ShieldAlert },
  ];

  return (
    <div className="flex w-64 flex-col border-r border-zinc-800 bg-zinc-950/50 p-4">
      <div className="mb-8 px-2">
        <h1 className="text-sm font-bold tracking-wider text-zinc-100">AI ORCHESTRATOR</h1>
        <p className="text-xs text-zinc-500">Gateway v4.1.0</p>
      </div>
      
      <nav className="space-y-1">
        {links.map((link) => {
          const Icon = link.icon;
          return (
            <NavLink
              key={link.name}
              to={link.path}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-100"
                }`
              }
            >
              <Icon className="h-4 w-4" />
              {link.name}
            </NavLink>
          );
        })}
      </nav>
    </div>
  );
}