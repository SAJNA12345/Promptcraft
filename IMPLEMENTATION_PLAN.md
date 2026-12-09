# Implementation Plan — AskAI Workbench

**Base Paper:** *How to Ask the AI: A User Perspective Survey for Large Language Model Prompting* (Yiqun Zhang, Yunfan Zhang, Mingjie Zhao, Sen Feng, and Yiu-ming Cheung; IEEE Transactions on Artificial Intelligence, Vol. 7, No. 10, Oct. 2026).

---

## 1. System Architecture Overview

AskAI Workbench operationalizes the paper's user-centered prompting taxonomy, decision table (Table II), multi-indicator capability framework (Fig. 4 & Fig. 5), task sensitivity & privacy considerations (Section II-C), and benchmark case studies (Section IV) into a production-ready adaptive prompting workbench with seven integrated ML/statistical engineering upgrades:

```
User Task + Preference Weights (Effectiveness, Speed, Cost)
   │
   ▼
[1. Privacy Guard] ──► Regex + Contextual NER PII masking & Risk Scoring
   │                    ├─ High/Critical Risk ──► Local Model Routing
   │                    └─ Low/Medium Risk   ──► Cloud/Standard Routing
   ▼
[2. Task Encoder] ───► Dense Embedding (SentenceTransformer / SVD-LSA)
   │                   + Structured Features (needs_facts, needs_code, risk_level, length)
   ▼
[3. Strategy Recommender]
   ├─ Supervised: Logistic Regression & Gradient Boosting / XGBoost trained on benchmark matrix
   └─ Online Bandit: LinUCB & Thompson Sampling (reward = quality - λ * cost)
   │
   ▼
[4. Prompt Builder & Linter]
   ├─ Random Forest / Gradient Boosting quality predictor (0–100)
   ├─ Exact TreeSHAP feature attribution explanations ("add output format", "add persona", etc.)
   └─ One-click prompt optimization & structural diff
   │
   ▼
[5. Cost-Aware Escalation Cascade + Verifiers]
   ├─ Tier 1: Zero-Shot (lowest latency & cost)
   │     └─► Verifier (Code AST+Unit Tests | Text Constraints | Reasoning Consistency)
   ├─ Tier 2 (on fail): Chain-of-Thought / Persona / Instruction
   │     └─► Verifier
   └─ Tier 3 (on fail): Self-Consistency (K=3 Majority Vote) / Self-Refine
   │
   ▼
[6. PII Restoration + Output & Explanation]
   │
   ├─► [7. Rigorous Judge Evaluation Lab] (Repeated runs, CIs, Bradley-Terry, LOO, Position-Swap, Krippendorff's α)
   └─► [8. Non-Expert User Study Lab] (Paired Baseline vs. AskAI Pipeline trials, Cohen's d, Wilcoxon/t-test)
```

---

## 2. Folder Structure

```
ask-ai-workbench/
├── IMPLEMENTATION_PLAN.md
├── README.md
├── .env.example
├── backend/
│   ├── requirements.txt
│   ├── main.py                     # FastAPI app, CORS, lifecycle, model loading, static serving
│   ├── config.py                   # Settings, LLM provider config, default paths
│   ├── database.py                 # SQLAlchemy engine, session factory, SQLite setup
│   ├── models.py                   # ORM models (Users, PipelineRuns, BanditState, EvalSuites, UserStudyTrials)
│   ├── schemas.py                  # Pydantic v2 request/response contracts
│   ├── auth.py                     # JWT authentication, PBKDF2 password hashing, RBAC dependencies
│   ├── seed.py                     # Seeds demo users, paper benchmarks, pre-computed evals, & N=16 study baseline
│   ├── train_models.py             # Reproducible training script for Task Encoder, Recommender, & Linter
│   ├── data/
│   │   ├── paper_benchmarks.py     # Exact data from Paper Tables I–III, Figs. 4, 5, 7, 9 & Case Studies
│   │   └── benchmark_tasks.json    # Curated & augmented training corpus across 6 task categories
│   ├── core/
│   │   ├── privacy_guard.py        # Regex + NER PII detection, reversible masking, sensitivity router
│   │   ├── task_encoder.py         # Dense semantic embeddings + explicit feature extraction
│   │   ├── recommender.py          # Supervised (LogReg/GBDT) + Online Contextual Bandit (LinUCB/Thompson)
│   │   ├── prompt_linter.py        # RF/GBDT prompt quality scorer + TreeSHAP attribution + auto-fixes
│   │   ├── llm_client.py           # Unified LLM adapter (OpenAI/Gemini/Ollama + deterministic task-aware engine)
│   │   ├── verifiers.py            # Code AST+UnitTest, Text Constraints, and Reasoning Majority-Vote verifiers
│   │   ├── cascade.py              # Cost-aware Zero-shot -> CoT -> Self-consistency escalation orchestrator
│   │   ├── evaluator.py            # Bradley-Terry MLE, Bootstrap CIs, Position-Swap, LOO, Krippendorff's α
│   │   └── user_study.py           # Paired baseline vs guided trial statistics (t-test, Wilcoxon, Cohen's d)
│   └── tests/
│       └── test_pipeline.py        # Comprehensive pytest suite covering every core module & API endpoint
└── frontend/
    ├── package.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── App.tsx                 # Main layout, theme toggle, JWT auth context, route navigation
        ├── api/client.ts           # Typed API client with JWT bearer header & error handling
        ├── types/index.ts          # TypeScript interfaces mirroring backend schemas
        ├── components/
        │   ├── Sidebar.tsx
        │   ├── AuthModal.tsx
        │   ├── RadarChart.tsx      # Custom SVG 5-indicator radar chart (paper Fig. 5b style)
        │   └── ShapWaterfall.tsx   # SHAP feature contribution horizontal bar visualization
        └── pages/
            ├── OverviewPage.tsx    # Paper methodology, taxonomy explorer, pipeline architecture, quick starts
            ├── WorkspacePage.tsx   # End-to-end interactive pipeline studio + live bandit feedback
            ├── AnalyticsPage.tsx   # Paper Fig.4/Table III benchmarks + Bradley-Terry & Krippendorff Judge Lab
            ├── UserStudyPage.tsx   # Non-expert user study validator + interactive A/B trial runner
            └── HistoryPage.tsx     # Persistent run history, privacy audit log, CSV/JSON/Print report export
```

---

## 3. Database Schema (SQLite via SQLAlchemy)

| Table | Key Columns | Purpose |
|---|---|---|
| `users` | `id`, `username`, `email`, `hashed_password`, `role` (`admin` \| `user`), `created_at` | Role-based JWT authentication |
| `pipeline_runs` | `id`, `user_id`, `raw_task_preview`, `masked_task`, `pii_count`, `risk_level`, `routed_model`, `task_category`, `recommended_strategy`, `recommender_mode`, `weights_json`, `prompt_initial`, `prompt_optimized`, `linter_score`, `shap_json`, `cascade_trace_json`, `final_tier`, `verifier_passed`, `total_cost_usd`, `total_latency_ms`, `final_output`, `user_rating`, `bandit_reward`, `created_at` | Full audit trail of every pipeline execution & bandit feedback |
| `bandit_arms` | `id`, `strategy`, `algorithm` (`linucb` \| `thompson`), `dim`, `A_matrix_json`, `b_vector_json`, `pulls`, `total_reward`, `updated_at` | Persistent contextual bandit state across restarts |
| `eval_runs` | `id`, `user_id`, `suite_name`, `strategies_json`, `judges_json`, `n_repeats`, `bradley_terry_json`, `krippendorff_alpha`, `position_swap_consistency`, `loo_sensitivity_json`, `raw_scores_json`, `created_at` | Statistically rigorous judge evaluation results |
| `user_study_trials` | `id`, `participant_id`, `experience_level`, `task_id`, `task_category`, `condition` (`baseline` \| `askai`), `prompt_used`, `iterations`, `latency_sec`, `quality_score`, `compliance_pass`, `ease_rating`, `cognitive_load`, `created_at` | Non-expert user study paired trials & validation data |

---

## 4. REST API Endpoints

- **Auth & Health**
  - `GET /api/health` — System health, loaded models, and LLM mode status
  - `POST /api/auth/register` — Create user account
  - `POST /api/auth/login` — Issue JWT access token
  - `GET /api/auth/me` — Current authenticated user profile
- **Paper Reference & Benchmarks**
  - `GET /api/paper/taxonomy` — Table I & Table II taxonomy, decision matrix, and 5 case studies
  - `GET /api/paper/benchmarks` — Exact Fig. 4, Fig. 5, Fig. 7, Fig. 9, and Table III data
- **Core Pipeline**
  - `POST /api/pipeline/privacy-check` — Preview PII masking, entity detections, and routing decision
  - `POST /api/pipeline/lint` — Score a draft prompt, compute SHAP attributions, and suggest one-click fixes
  - `POST /api/pipeline/recommend` — Encode task and rank strategies using supervised + bandit models & custom weights
  - `POST /api/pipeline/run` — Execute full end-to-end pipeline (`Privacy -> Encode -> Recommend -> Lint/Build -> Cascade -> Restore`) and persist run
  - `POST /api/pipeline/feedback` — Submit user quality rating (1–5) to update online LinUCB / Thompson Sampling bandit
- **Rigorous Evaluation (Judge Upgrade)**
  - `POST /api/eval/run` — Run repeated-trial + position-swapped multi-judge evaluation with Bradley-Terry, CIs, LOO, and Krippendorff's α
  - `GET /api/eval/history` — List saved evaluation suites
- **User Study Validation**
  - `GET /api/study/summary` — Paired statistical summary (means, 95% CIs, paired t-test, Wilcoxon, Cohen's d, win rates)
  - `POST /api/study/trial` — Submit a live non-expert user study trial (Baseline vs. AskAI)
- **History, Export & Admin**
  - `GET /api/runs` — Paginated, filterable user run history (Admin sees all; Standard User sees own + demo)
  - `GET /api/runs/export/csv` — Downloadable CSV report of pipeline runs
  - `POST /api/admin/retrain` — (Admin only) Re-run model training pipeline and reload artifacts

---

## 5. UI Wireframes & Navigation

1. **Overview / Home**: Hero summary of Zhang et al. (IEEE TAI 2026), interactive 6-stage pipeline flowchart, Organizational vs. Innovative strategy matrix (Table II), and 1-click "Load in Workspace" buttons for all 5 paper case studies + PII-sensitive tasks.
2. **Pipeline Studio (Main Workspace)**:
   - Left Rail: Task input, Domain preset picker, Effectiveness / Speed / Cost sliders, Recommender mode (`Hybrid Supervised+Bandit`, `LinUCB`, `Thompson Sampling`, `Supervised GBDT`), and Privacy Guard strictness toggle.
   - Center/Right Stage: Live step-by-step expandable cards for (1) Privacy Guard & Routing, (2) Task Encoder & Strategy Recommender, (3) Prompt Quality Linter with SHAP attribution bars & "Apply All Fixes", (4) Escalation Cascade Trace (`Zero-Shot → CoT → Self-Consistency`) with Verifier status pills, and (5) Final Restored Output + Live Bandit Feedback Rating.
3. **Analytics & Judge Lab**:
   - Tab A: Base Paper Benchmarks (5-indicator Radar Chart from Fig. 5, Fig. 4 category bars, Table III LeetCode accuracy/latency/lines comparison, Fig. 9 word compliance).
   - Tab B: Rigorous Judge Evaluation Runner — configure task domain, repeats, and judge panel; inspect Bradley-Terry latent strength intervals, Krippendorff's α, Position-Swap agreement, and Leave-One-Out rank stability.
4. **User Study Lab**: Non-expert validation results ($N=16+$ paired study) with effect-size cards (Quality gain, Compliance lift, Cognitive load reduction, Time saved) plus interactive live A/B Trial Runner.
5. **History & Reports**: Filterable table of database-persisted runs, privacy routing badges, expandable run inspection drawer, and CSV/JSON/Print PDF report export.
