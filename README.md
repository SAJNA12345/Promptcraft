# PromptCraft

**Full-Stack Adaptive Prompting & Statistical Evaluation Platform**

---

## Architecture & Implemented Capabilities

### End-to-End Pipeline
`User Task` → **Privacy Guard** → **Task Encoder & Learned Recommender** → **SHAP Prompt Linter & Builder** → **Verifier-Driven Escalation Cascade** → **Restored Output & Explanation**

1. **Prompting Taxonomy & Empirical Benchmarks (`backend/data/paper_benchmarks.py`)**:
   - Prompting Strategy Taxonomy & Task-Strategy Decision Matrix across **Organizational** (`General Conversation`, `Knowledge Q&A`, `Natural Language Assistance`) and **Innovative** (`Reasoning & Logical Analysis`, `Content Generation`, `Code Assistance`) tasks.
   - Five-indicator capability benchmarks, algorithmic coding difficulty tiers (Simple/Medium/Hard), and interactive case study & privacy presets.
2. **Privacy Guard (`backend/core/privacy_guard.py`)**:
   - Regex + contextual/spaCy NER detects `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `API_KEY`, `IP_ADDRESS`, `FINANCIAL_AMOUNT`, `PERSON`, and `ORG`.
   - Masks sensitive spans with reversible typed placeholders, routes sensitive tasks strictly to the **local model**, and restores PII in the final output.
3. **Task Encoder & Learned Strategy Recommender (`backend/core/task_encoder.py`, `backend/core/recommender.py`)**:
   - Dense semantic embeddings + explicit features (`needs_facts`, `needs_code`, `risk_level`, `length`, `is_creative`, `is_multistep_reasoning`).
   - **Supervised**: `LogisticRegression` + `XGBoost`/`GradientBoostingClassifier` trained on `benchmark_tasks.json`.
   - **Online Contextual Bandit**: `LinUCB` & `Thompson Sampling` persisted in SQLite (`reward = quality - λ * cost`), dynamically parameterized by user-adjustable **Effectiveness**, **Speed**, and **Cost** sliders.
4. **Prompt Quality Scorer / Linter (`backend/core/prompt_linter.py`)**:
   - `RandomForestRegressor` quality predictor (0–100) with **exact TreeSHAP feature attributions** and one-click structural fixes (persona, output format, constraints, step decomposition, edge-case cues).
5. **Cost-Aware Escalation Cascade (`backend/core/cascade.py`, `backend/core/verifiers.py`)**:
   - Starts at `zero_shot` and escalates (`→ chain_of_thought / recommended → self_consistency`) **only** when domain verifiers fail:
     - **Code Verifier**: AST syntax check + sandboxed Python execution & edge-case unit tests.
     - **Text Constraint Verifier**: Word-count bounds, numbered item counts, email structure.
     - **Reasoning Verifier**: Stepwise deduction check & `K=3` majority-vote consistency.
6. **Statistically Rigorous Evaluation (`backend/core/evaluator.py`)**:
   - Repeated multi-judge trials, 95% bootstrap confidence intervals, **Position-Swap** de-biasing, **Bradley–Terry MLE** rankings, **Leave-One-Out (LOO)** judge sensitivity, and **Krippendorff's α**.
7. **Non-Expert User Study Validation (`backend/core/user_study.py`)**:
   - Pre-seeded paired within-subject study (`N=16` non-expert participants, 32 paired observations) plus live trial logging with paired *t*-test, Wilcoxon signed-rank, and Cohen's *d*.
8. **Role-Based JWT Auth & Persistent Reporting**:
   - SQLite persistence via SQLAlchemy, `admin` and `user` roles (`admin`/`admin1234`, `researcher`/`demo1234`), CSV export (`/api/runs/export/csv`), and print-ready PDF views.

---

## Local Setup & Run Commands

### 1. Backend (FastAPI + ML Core)
```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe train_models.py
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001 --reload
```
API docs available at `http://127.0.0.1:8001/docs` (and when `frontend/dist` is built, the full UI is also served at `http://127.0.0.1:8001/`).

### 2. Frontend (React + Vite + Tailwind CSS)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5174/`.

### 3. Automated Tests
```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

### Optional Free-Tier LLM Providers
Copy `.env.example` to `.env` and populate `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), `GROQ_API_KEY` (`openai/gpt-oss-120b`), `OPENROUTER_API_KEY` (`openrouter/free`), or run local Ollama (`llama3.2`). When unconfigured, the built-in deterministic local execution engine runs all pipeline stages, verifiers, and cascades out of the box.
