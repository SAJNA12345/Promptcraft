import React, { useEffect, useMemo, useState } from "react";
import {
  Play,
  Wand2,
  ShieldCheck,
  Cpu,
  CheckCircle2,
  AlertCircle,
  Clock,
  Coins,
  Hash,
  KeyRound,
  PlugZap,
  Sparkles,
} from "lucide-react";
import Navbar from "../components/Navbar";
import { fetchProviders, runPromptStudio, testProviderConnection } from "../api/llm";

const LANGUAGES = ["English", "Hindi", "Malayalam", "Tamil"];

const EXAMPLE_PROMPTS = [
  {
    label: "Daily Planning",
    text: "List three things I should do to prepare for a software engineering interview.",
    audience: "Final-year CS student",
    tone: "Encouraging",
    wordLimit: "150",
    outputFormat: "Numbered list",
  },
  {
    label: "Algorithmic Code",
    text: "Write a Python function to find the longest palindromic substring in a given string and explain edge cases.",
    audience: "Backend developer",
    tone: "Technical & concise",
    wordLimit: "",
    outputFormat: "Code + complexity note",
  },
  {
    label: "Email Draft",
    text: "Draft an email to my team letting them know the Project Alpha deadline is pushed back 1 week due to unexpected bugs.",
    audience: "Engineering team",
    tone: "Casual & supportive",
    wordLimit: "120",
    outputFormat: "Email",
  },
];

function buildAssembledPrompt({ prompt, audience, tone, wordLimit, outputFormat, language }) {
  const constraints = [];
  if (audience.trim()) constraints.push(`Target audience: ${audience.trim()}`);
  if (tone.trim()) constraints.push(`Tone: ${tone.trim()}`);
  if (wordLimit) constraints.push(`Maximum length: ${wordLimit} words`);
  if (outputFormat.trim()) constraints.push(`Output format: ${outputFormat.trim()}`);
  if (language && language.toLowerCase() !== "english") {
    constraints.push(`Respond in language: ${language}`);
  }
  const base = prompt.trim();
  if (!base) return "";
  if (constraints.length === 0) return base;
  return `${base}\n\nConstraints:\n${constraints.map((c) => `- ${c}`).join("\n")}`;
}

export default function PromptStudioPage() {
  // Left panel state
  const [rawPrompt, setRawPrompt] = useState("");
  const [audience, setAudience] = useState("");
  const [tone, setTone] = useState("");
  const [wordLimit, setWordLimit] = useState("");
  const [outputFormat, setOutputFormat] = useState("");
  const [language, setLanguage] = useState("English");

  // Provider / right panel state
  const [providers, setProviders] = useState([]);
  const [provider, setProvider] = useState("gemini");
  const [model, setModel] = useState("gemini-3.5-flash-lite");
  const [sessionApiKey, setSessionApiKey] = useState("");
  const [editablePrompt, setEditablePrompt] = useState("");

  // Execution & connection feedback
  const [loadingProviders, setLoadingProviders] = useState(true);
  const [testingConn, setTestingConn] = useState(false);
  const [connStatus, setConnStatus] = useState(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    let active = true;
    fetchProviders()
      .then((list) => {
        if (!active) return;
        setProviders(list);
        const preferred = list.find((p) => p.configured_in_env) || list[0];
        if (preferred) {
          setProvider(preferred.id);
          setModel(preferred.default_model);
        }
      })
      .catch(() => {
        if (active) setProviders([]);
      })
      .finally(() => {
        if (active) setLoadingProviders(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const currentProviderMeta = useMemo(
    () => providers.find((p) => p.id === provider) || null,
    [providers, provider]
  );

  const wordCount = useMemo(
    () => (rawPrompt.trim() ? rawPrompt.trim().split(/\s+/).length : 0),
    [rawPrompt]
  );

  const handleProviderChange = (nextProviderId) => {
    setProvider(nextProviderId);
    setConnStatus(null);
    const meta = providers.find((p) => p.id === nextProviderId);
    if (meta) {
      setModel(meta.default_model);
    }
  };

  const handlePreparePrompt = () => {
    const assembled = buildAssembledPrompt({
      prompt: rawPrompt,
      audience,
      tone,
      wordLimit,
      outputFormat,
      language,
    });
    setEditablePrompt(assembled);
  };

  const applyExample = (ex) => {
    setRawPrompt(ex.text);
    setAudience(ex.audience);
    setTone(ex.tone);
    setWordLimit(ex.wordLimit);
    setOutputFormat(ex.outputFormat);
    setEditablePrompt(
      buildAssembledPrompt({
        prompt: ex.text,
        audience: ex.audience,
        tone: ex.tone,
        wordLimit: ex.wordLimit,
        outputFormat: ex.outputFormat,
        language,
      })
    );
    setRunError("");
  };

  const handleTestConnection = async () => {
    setTestingConn(true);
    setConnStatus(null);
    try {
      const res = await testProviderConnection({
        provider,
        model,
        apiKeyOverride: sessionApiKey.trim() || undefined,
      });
      setConnStatus({ ok: true, message: res.message });
    } catch (err) {
      setConnStatus({ ok: false, message: err.message || "Connection test failed." });
    } finally {
      setTestingConn(false);
    }
  };

  const handleRunPrompt = async () => {
    const promptToSend = (editablePrompt || rawPrompt).trim();
    if (!promptToSend) {
      setRunError("Please enter a prompt before running.");
      return;
    }

    setRunning(true);
    setRunError("");
    try {
      // If user edited the right-panel prompt directly, send it cleanly; otherwise assemble from left panel
      const usingCustomRightPrompt = Boolean(editablePrompt.trim());
      const res = await runPromptStudio({
        prompt: promptToSend,
        provider,
        model,
        audience: usingCustomRightPrompt ? undefined : audience,
        tone: usingCustomRightPrompt ? undefined : tone,
        wordLimit: usingCustomRightPrompt ? undefined : wordLimit,
        outputFormat: usingCustomRightPrompt ? undefined : outputFormat,
        language: usingCustomRightPrompt ? "English" : language,
        apiKeyOverride: sessionApiKey.trim() || undefined,
      });
      setResult(res);
      if (!editablePrompt.trim()) {
        setEditablePrompt(res.assembled_prompt);
      }
    } catch (err) {
      setRunError(err.message || "Failed to execute prompt.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950">
      <Navbar />

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        <div className="mb-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-lg font-semibold text-slate-900 dark:text-white">
              Prompt Studio
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Draft your rough prompt, configure constraints, and execute across Gemini, Groq, OpenAI, or local Ollama.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-slate-500 dark:text-slate-400 mr-1">Examples:</span>
            {EXAMPLE_PROMPTS.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => applyExample(ex)}
                className="px-2.5 py-1 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-indigo-400 dark:hover:border-indigo-500 transition-colors"
              >
                {ex.label}
              </button>
            ))}
          </div>
        </div>

        {/* 3-Panel Studio Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          {/* LEFT PANEL: Input & Optional Fields */}
          <section className="lg:col-span-4 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white flex items-center gap-2">
                <span className="h-5 w-5 rounded-md bg-indigo-100 dark:bg-indigo-950 text-indigo-600 dark:text-indigo-400 text-xs font-bold flex items-center justify-center">
                  1
                </span>
                Rough Prompt & Context
              </h2>
              <span className="text-[11px] text-slate-400">
                {wordCount} {wordCount === 1 ? "word" : "words"}
              </span>
            </div>

            <div>
              <textarea
                rows={6}
                value={rawPrompt}
                onChange={(e) => setRawPrompt(e.target.value)}
                placeholder="Type your rough prompt here... e.g. 'Explain how JWT authentication works in FastAPI'"
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3.5 py-2.5 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500 resize-y"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Target Audience
                </label>
                <input
                  type="text"
                  value={audience}
                  onChange={(e) => setAudience(e.target.value)}
                  placeholder="e.g. Beginner developer"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>

              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Tone
                </label>
                <input
                  type="text"
                  value={tone}
                  onChange={(e) => setTone(e.target.value)}
                  placeholder="e.g. Clear & concise"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>

              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Word Limit
                </label>
                <input
                  type="number"
                  min={10}
                  max={5000}
                  value={wordLimit}
                  onChange={(e) => setWordLimit(e.target.value)}
                  placeholder="e.g. 150"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>

              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Output Format
                </label>
                <input
                  type="text"
                  value={outputFormat}
                  onChange={(e) => setOutputFormat(e.target.value)}
                  placeholder="e.g. Bullet points, JSON"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                Output Language
              </label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {LANGUAGES.map((lang) => (
                  <option key={lang} value={lang}>
                    {lang}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              onClick={handlePreparePrompt}
              disabled={!rawPrompt.trim()}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-xs font-semibold shadow-sm transition-colors"
            >
              <Wand2 className="w-4 h-4" />
              <span>Analyze &amp; Prepare Prompt</span>
            </button>
          </section>

          {/* MIDDLE PANEL: Diagnostics & Upcoming Intelligence Pipeline */}
          <section className="lg:col-span-3 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 shadow-sm space-y-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <span className="h-5 w-5 rounded-md bg-emerald-100 dark:bg-emerald-950 text-emerald-600 dark:text-emerald-400 text-xs font-bold flex items-center justify-center">
                2
              </span>
              Prompt Diagnostics
            </h2>

            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-3 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-slate-500 dark:text-slate-400">Input Length</span>
                <span className="font-medium text-slate-800 dark:text-slate-200">
                  {wordCount} words / {rawPrompt.length} chars
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-500 dark:text-slate-400">Target Language</span>
                <span className="font-medium text-slate-800 dark:text-slate-200">{language}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-500 dark:text-slate-400">Active Constraints</span>
                <span className="font-medium text-slate-800 dark:text-slate-200">
                  {[audience, tone, wordLimit, outputFormat].filter(Boolean).length} set
                </span>
              </div>
            </div>

            {currentProviderMeta && (
              <div className="rounded-xl border border-indigo-200/70 dark:border-indigo-900/60 bg-indigo-50/60 dark:bg-indigo-950/30 p-3 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-indigo-900 dark:text-indigo-200 flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5" />
                    {currentProviderMeta.name}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                      currentProviderMeta.configured_in_env || sessionApiKey.trim() || !currentProviderMeta.requires_api_key
                        ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300"
                        : "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300"
                    }`}
                  >
                    {currentProviderMeta.is_local
                      ? "Local"
                      : currentProviderMeta.configured_in_env
                      ? ".env Ready"
                      : sessionApiKey.trim()
                      ? "Session Key"
                      : "Key Needed"}
                  </span>
                </div>
                <p className="text-[11px] text-indigo-700 dark:text-indigo-300 leading-relaxed">
                  {currentProviderMeta.free_tier_note}
                </p>
              </div>
            )}

            <div className="space-y-2 pt-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Pipeline Modules
              </div>
              {[
                {
                  title: "Task Classifier & Strategy Engine",
                  phase: "Phase 2",
                  desc: "Auto-detects the 6 survey task types & rewrites via decision table.",
                },
                {
                  title: "Privacy Shield & Safety Check",
                  phase: "Phase 3",
                  desc: "PII/API key redaction, injection guard & Complexity Guard.",
                },
                {
                  title: "Multi-LLM Judge Panel",
                  phase: "Phase 4",
                  desc: "Scores 5 survey indicators with cross-model variance.",
                },
              ].map((item) => (
                <div
                  key={item.title}
                  className="rounded-xl border border-dashed border-slate-200 dark:border-slate-800 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-700 dark:text-slate-200 flex items-center gap-1.5">
                      <ShieldCheck className="w-3.5 h-3.5 text-slate-400" />
                      {item.title}
                    </span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400">
                      {item.phase}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{item.desc}</p>
                </div>
              ))}
            </div>
          </section>

          {/* RIGHT PANEL: Editable Prompt, Model Selection & Output */}
          <section className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white flex items-center gap-2">
                <span className="h-5 w-5 rounded-md bg-violet-100 dark:bg-violet-950 text-violet-600 dark:text-violet-400 text-xs font-bold flex items-center justify-center">
                  3
                </span>
                Prompt Execution &amp; Output
              </h2>
              <button
                type="button"
                onClick={handleTestConnection}
                disabled={testingConn || loadingProviders}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 transition-colors"
              >
                <PlugZap className="w-3.5 h-3.5" />
                <span>{testingConn ? "Testing..." : "Test Provider"}</span>
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  LLM Provider
                </label>
                <select
                  value={provider}
                  disabled={loadingProviders}
                  onChange={(e) => handleProviderChange(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                >
                  {providers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Model
                </label>
                <select
                  value={model}
                  disabled={loadingProviders || !currentProviderMeta}
                  onChange={(e) => setModel(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                >
                  {(currentProviderMeta?.models || [model]).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {currentProviderMeta?.requires_api_key && (
              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">
                  Session API Key Override{" "}
                  <span className="text-slate-400 font-normal">
                    (optional if configured in backend/.env; memory-only)
                  </span>
                </label>
                <div className="relative">
                  <KeyRound className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="password"
                    value={sessionApiKey}
                    onChange={(e) => setSessionApiKey(e.target.value)}
                    placeholder="Leave empty to use backend .env key"
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 pl-8 pr-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  />
                </div>
              </div>
            )}

            {connStatus && (
              <div
                className={`rounded-xl px-3 py-2 text-xs flex items-center gap-2 border ${
                  connStatus.ok
                    ? "border-emerald-200 dark:border-emerald-900/60 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300"
                    : "border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300"
                }`}
              >
                {connStatus.ok ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                ) : (
                  <AlertCircle className="w-4 h-4 shrink-0" />
                )}
                <span>{connStatus.message}</span>
              </div>
            )}

            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-[11px] font-medium text-slate-600 dark:text-slate-400">
                  Assembled / Editable Prompt
                </label>
                {editablePrompt && (
                  <button
                    type="button"
                    onClick={() => setEditablePrompt("")}
                    className="text-[11px] text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
                  >
                    Clear
                  </button>
                )}
              </div>
              <textarea
                rows={4}
                value={editablePrompt}
                onChange={(e) => setEditablePrompt(e.target.value)}
                placeholder="Click 'Analyze & Prepare Prompt' on the left, or edit your final prompt directly here..."
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500 resize-y"
              />
            </div>

            <button
              type="button"
              onClick={handleRunPrompt}
              disabled={running || (!rawPrompt.trim() && !editablePrompt.trim())}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white text-xs font-semibold shadow-sm transition-colors"
            >
              <Play className="w-4 h-4" />
              <span>{running ? "Running LLM..." : "Run Prompt"}</span>
            </button>

            {runError && (
              <div className="rounded-xl border border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/40 px-3.5 py-2.5 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{runError}</span>
              </div>
            )}

            {/* Output Panel */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-3.5 min-h-[180px] flex flex-col">
              <div className="flex items-center justify-between mb-2 pb-2 border-b border-slate-200 dark:border-slate-800">
                <span className="text-xs font-semibold text-slate-700 dark:text-slate-200 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-indigo-500" />
                  Model Response
                </span>
                {result && (
                  <div className="flex items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      {result.latency_ms} ms
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Hash className="w-3 h-3" />
                      {result.total_tokens} tok
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Coins className="w-3 h-3" />${result.estimated_cost_usd.toFixed(5)}
                    </span>
                  </div>
                )}
              </div>

              {result ? (
                <div className="text-xs sm:text-sm text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed overflow-y-auto max-h-[340px]">
                  {result.output}
                </div>
              ) : (
                <div className="flex-1 flex items-center justify-center text-xs text-slate-400 text-center py-8">
                  Run a prompt to inspect the response, latency, token usage, and estimated cost.
                </div>
              )}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
