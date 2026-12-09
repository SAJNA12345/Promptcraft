import React, { useEffect, useState } from "react";
import { api, getStoredToken, setStoredToken } from "./api/client";
import { AuthModal } from "./components/AuthModal";
import { Sidebar, type NavTab } from "./components/Sidebar";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { HistoryPage } from "./pages/HistoryPage";
import { OverviewPage } from "./pages/OverviewPage";
import { UserStudyPage } from "./pages/UserStudyPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import type { CaseStudyPreset, User } from "./types";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [darkMode, setDarkMode] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [selectedPreset, setSelectedPreset] = useState<CaseStudyPreset | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [darkMode]);

  useEffect(() => {
    if (getStoredToken()) {
      api
        .me()
        .then(setUser)
        .catch(() => setStoredToken(null));
    }
  }, []);

  const handleLoadPreset = (preset: CaseStudyPreset) => {
    setSelectedPreset(preset);
    setActiveTab("workspace");
  };

  const handleLogout = () => {
    setStoredToken(null);
    setUser(null);
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-slate-100 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((d) => !d)}
        user={user}
        onOpenAuth={() => setAuthOpen(true)}
        onLogout={handleLogout}
      />

      <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-8 overflow-y-auto">
        <div className="mx-auto max-w-7xl">
          {activeTab === "overview" && (
            <OverviewPage
              onLoadPreset={handleLoadPreset}
              onGoWorkspace={() => setActiveTab("workspace")}
            />
          )}
          {activeTab === "workspace" && <WorkspacePage initialPreset={selectedPreset} />}
          {activeTab === "analytics" && <AnalyticsPage />}
          {activeTab === "study" && <UserStudyPage />}
          {activeTab === "history" && <HistoryPage />}
        </div>
      </main>

      <AuthModal
        open={authOpen}
        onClose={() => setAuthOpen(false)}
        onAuthenticated={setUser}
      />
    </div>
  );
}
