import type {
  EvalRunResponse,
  HistoryRunItem,
  LintResponse,
  PipelineRunResponse,
  PreferenceWeights,
  PrivacyCheckResponse,
  RecommendResponse,
  User,
} from "../types";

const TOKEN_KEY = "promptcraft_jwt_token";

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; models_loaded: boolean; providers: Record<string, unknown> }>("/api/health"),

  getLLMSettings: () => request<Record<string, any>>("/api/settings/llm"),

  saveLLMSettings: (payload: {
    preferred_provider: string;
    gemini_api_key?: string;
    gemini_model?: string;
    groq_api_key?: string;
    groq_model?: string;
    openrouter_api_key?: string;
    openrouter_model?: string;
    ollama_base_url?: string;
    ollama_model?: string;
  }) =>
    request<Record<string, any>>("/api/settings/llm", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  login: (username: string, password: string) =>
    request<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),

  register: (username: string, email: string, password: string) =>
    request<{ access_token: string; user: User }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, email, password, role: "user" }),
    }),

  me: () => request<User>("/api/auth/me"),

  getTaxonomy: () => request<any>("/api/reference/taxonomy"),
  getBenchmarks: () => request<any>("/api/reference/benchmarks"),

  privacyCheck: (text: string, strict_mode: boolean) =>
    request<PrivacyCheckResponse>("/api/pipeline/privacy-check", {
      method: "POST",
      body: JSON.stringify({ text, strict_mode }),
    }),

  recommend: (task: string, weights: PreferenceWeights, recommender_mode: string) =>
    request<RecommendResponse>("/api/pipeline/recommend", {
      method: "POST",
      body: JSON.stringify({ task, weights, recommender_mode }),
    }),

  lintPrompt: (task: string, prompt: string, strategy: string) =>
    request<LintResponse>("/api/pipeline/lint", {
      method: "POST",
      body: JSON.stringify({ task, prompt, strategy }),
    }),

  runPipeline: (payload: {
    task: string;
    draft_prompt?: string;
    weights: PreferenceWeights;
    recommender_mode: string;
    auto_apply_linter_fixes: boolean;
    strict_privacy: boolean;
    enable_cascade: boolean;
    strategy_override?: string;
  }) =>
    request<PipelineRunResponse>("/api/pipeline/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  submitFeedback: (run_id: number, rating: number, algorithm: "linucb" | "thompson") =>
    request<{ run_id: number; strategy: string; algorithm: string; reward: number; pulls: number; avg_reward: number }>(
      "/api/pipeline/feedback",
      {
        method: "POST",
        body: JSON.stringify({ run_id, rating, algorithm }),
      }
    ),

  getBanditStats: (algorithm: "linucb" | "thompson") =>
    request<Array<{ strategy: string; pulls: number; total_reward: number; avg_reward: number }>>(
      `/api/bandit/stats?algorithm=${algorithm}`
    ),

  runEvaluation: (payload: {
    suite_name: string;
    task_category: string;
    strategies: string[];
    judges: string[];
    n_repeats: number;
  }) =>
    request<EvalRunResponse>("/api/eval/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listEvalHistory: () => request<any[]>("/api/eval/history"),

  getStudySummary: () => request<any>("/api/study/summary"),

  submitStudyTrial: (payload: any) =>
    request<{ id: number; status: string }>("/api/study/trial", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listRuns: (params?: { category?: string; route_only?: string }) => {
    const q = new URLSearchParams();
    if (params?.category) q.set("category", params.category);
    if (params?.route_only) q.set("route_only", params.route_only);
    const qs = q.toString() ? `?${q.toString()}` : "";
    return request<HistoryRunItem[]>(`/api/runs${qs}`);
  },
};
