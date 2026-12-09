import React from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  History,
  LogIn,
  LogOut,
  Moon,
  Sparkles,
  Sun,
  Users,
} from "lucide-react";
import type { User } from "../types";

export type NavTab = "overview" | "workspace" | "analytics" | "study" | "history";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  darkMode: boolean;
  onToggleDark: () => void;
  user: User | null;
  onOpenAuth: () => void;
  onLogout: () => void;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; sub: string; icon: React.FC<{ className?: string }> }> = [
  { id: "overview", label: "Overview & Taxonomy", sub: "Strategy Matrix & Architecture", icon: BookOpen },
  { id: "workspace", label: "Pipeline Studio", sub: "Privacy · Bandit · Cascade", icon: Sparkles },
  { id: "analytics", label: "Analytics & Judge Lab", sub: "Benchmarks · Bradley-Terry", icon: BarChart3 },
  { id: "study", label: "User Study Lab", sub: "Non-Expert Validation", icon: Users },
  { id: "history", label: "History & Reports", sub: "Audit Logs · CSV/PDF", icon: History },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  darkMode,
  onToggleDark,
  user,
  onOpenAuth,
  onLogout,
}) => {
  return (
    <aside className="no-print w-full lg:w-72 shrink-0 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/95 flex flex-col justify-between">
      <div className="p-5">
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-lg shadow-indigo-600/30">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900 dark:text-white">
                PromptCraft
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Adaptive ML Prompting
              </p>
            </div>
          </div>

          <button
            onClick={onToggleDark}
            aria-label="Toggle theme"
            className="rounded-lg border border-slate-200 dark:border-slate-700 p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>

        <nav className="grid grid-cols-2 lg:grid-cols-1 gap-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                className={`flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-left transition-all ${
                  active
                    ? "bg-indigo-600 text-white shadow-md shadow-indigo-600/20"
                    : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/70"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-white" : "text-indigo-500"}`} />
                <div>
                  <div className="text-sm font-semibold leading-tight">{item.label}</div>
                  <div className={`text-[11px] ${active ? "text-indigo-100" : "text-slate-400"}`}>
                    {item.sub}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="p-4 border-t border-slate-200 dark:border-slate-800">
        {user ? (
          <div className="flex items-center justify-between rounded-xl bg-slate-100 dark:bg-slate-800/80 px-3 py-2.5">
            <div>
              <div className="text-xs font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
                {user.username}
                <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] uppercase text-indigo-600 dark:text-indigo-300">
                  {user.role}
                </span>
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">{user.email}</div>
            </div>
            <button
              onClick={onLogout}
              title="Sign out"
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-700"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <button
            onClick={onOpenAuth}
            className="w-full flex items-center justify-center gap-2 rounded-xl border border-slate-300 dark:border-slate-700 px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <LogIn className="h-4 w-4 text-indigo-500" />
            Sign In / Switch Role
          </button>
        )}
      </div>
    </aside>
  );
};
