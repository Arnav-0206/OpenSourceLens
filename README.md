# OpenSourceLens

**Deep, evidence-backed intelligence for any public GitHub repository.**

Submit a public GitHub URL or `owner/repo` slug, and OpenSourceLens collects rich underlying engineering and community data exposed by GitHub's public APIs—commits, contributors, issues, comments, pull requests, code reviews, releases, and GitHub Discussions—and analyzes it using **statistical Data Science, Machine Learning, and Deep Learning**.

Instead of repeating surface-level GitHub counters (stars, forks, raw totals), OpenSourceLens helps **contributors**, **maintainers**, and **anyone evaluating a repository** understand how a project actually behaves beneath the surface.

> **Start here:** Read [docs/product-vision.md](./docs/product-vision.md) for the complete, jargon-free explanation of what OpenSourceLens covers, what is out of scope, what already runs today, and the stepwise execution roadmap.

---

## Academic Conference Paper (IEEE)

> **Paper Title:** *Beyond Vanity Metrics: An Empirical Study of Statistical Integrity, Cross-Repository NLP Generalization, and Resolution Predictability in Open-Source Software Ecosystems*  
> **Authors:** **Arnav Gupta**, **Shaurya Rastogi** (*Bennett University, Greater Noida, India*)  
> **Contact Email:** `arnav.guptaa2020@gmail.com`  
> **Preprint / Publication PDF:** [`conference-paper/OpenSourceLens_Conference_Paper.pdf`](conference-paper/OpenSourceLens_Conference_Paper.pdf) (or [`conference-paper/main.pdf`](conference-paper/main.pdf))  
> **Complete Package:** [`conference-paper/`](conference-paper/) — Includes IEEE 2-column LaTeX source ([`main.tex`](conference-paper/main.tex)), verified BibTeX citations ([`references.bib`](conference-paper/references.bib)), and reproducible figure scripts ([`generate_figures.py`](conference-paper/generate_figures.py)).

### Abstract & Empirical Contributions

Modern software infrastructure depends heavily on open-source software (OSS) ecosystems hosted on collaborative forges such as GitHub. Yet developers, maintainers, and institutional evaluators still rely overwhelmingly on surface-level vanity metrics—stars, forks, and raw open-issue totals—that obscure true engineering velocity, review bottlenecks, and contributor concentration risks.

This research paper presents an empirical investigation of OSS telemetry and issue intelligence grounded in a reproducible, rate-budgeted analytical framework across a 4-ecosystem benchmark corpus ($N=2{,}328$ issues across `microsoft/vscode`, `pytorch/pytorch`, `kubernetes/kubernetes`, `huggingface/transformers`) and three live unseen repositories (`RocketChat/Rocket.Chat`, `pallets/click`, `git/git`):

1. **Model Paradigm & Truncation Dynamics (RQ1):** A compact $0.94$\,MB Platt-calibrated TF-IDF LinearSVC pipeline achieves **$81.56\%$ accuracy** ($0.8213$ Macro-F1, $1.54$\,ms/sample), outperforming a $66.37$M-parameter fine-tuned DistilBERT encoder ($75.32\%$ accuracy, $64.86$\,ms/sample); error diagnostics reveal that $256$-token truncation degrades DistilBERT from $82.65\%$ on short reports down to $68.75\%$ on verbose logs.
2. **Cross-Repository Transfer & Abstention (RQ2):** Strict Leave-One-Repo-Out (LORO) validation exposes severe cross-project domain shift ($29.92\%$ raw mean accuracy), which confidence- and entropy-calibrated abstention elevates to **$52.86\%$ mean confident accuracy** (up to **$69.74\%$** on `vscode`).
3. **Dense Semantic Duplicate Retrieval (RQ3):** Compact $384$-dimensional dense embeddings (`all-MiniLM-L6-v2`) outperform lexical TF-IDF on duplicate/related retrieval ($N=120$ queries; **MRR $0.6850$** vs. $0.6361$; **Hit@1 $64.17\%$** vs. $56.67\%$), achieving **$100.0\%$ noise rejection** and $92.88\%$ label concordance at cosine $\ge 0.70$.
4. **Resolution-Time Econometric Feasibility (RQ4):** Multivariate econometric analysis proves repository governance accounts for **$71.11\%$ of explainable variance** in log-resolution hours, causing within-repository regression $R^2$ to collapse to $[-0.041, +0.181]$ and proving that non-parametric Kaplan–Meier survival modeling (and coarse advisory velocity tiers, $88.11\%$ adjacent $\pm 1$-tier accuracy) must replace exact-hour forecasts.
5. **Statistical Integrity & Live Unseen Telemetry (RQ5):** Strict non-zero coercion and explicit confidence penalties transparently capture divergent workflows (such as Git's mailing-list governance) without polluting metrics.

---

## What OpenSourceLens Helps You Understand

- **If you want to contribute:** *How quickly do human maintainers actually respond to pull requests? Which issues stay open for months versus closing within days? Have other contributors already filed duplicate or closely related issues?*
- **If you maintain a repository:** *Is development momentum speeding up or slowing down? Does the project depend too heavily on one or two contributors (`BF50` / Gini concentration)? Which topics keep recurring across open issues?*
- **If you are evaluating a project:** *Are releases predictable (`CV_release`, SemVer compliance) or sporadic? Do spikes in churn or commit velocity align with incoming bug reports or PR review delays?*

---

## Scope Boundaries (In Scope vs. Out of Scope)

| In Scope | Explicitly Out of Scope |
|---|---|
| Any eligible **public** GitHub repository (`owner/repo` or URL) | Static source-code inspection, AST parsing, or code-complexity auditing |
| Rich public **GitHub API** telemetry: issues, comments, labels, assignees, reactions, PRs, PR reviews, inline review comments, branches/diffs, commits, contributors, releases, and **GitHub Discussions** | GitHub Actions / CI-CD workflow log analytics |
| Statistical analytics, survival curves, inequality/bus factor, generalizable issue/PR classification, per-repo duplicate similarity, and topic discovery | Dependency graph / SBOM / security vulnerability scanning |
| Interactive analytical dashboards, visual charts, and consolidated reports | Conversational AI / RAG chatbot interfaces |

The four repositories bundled in `data/` (`microsoft/vscode`, `pytorch/pytorch`, `kubernetes/kubernetes`, `huggingface/transformers`) are strictly **offline benchmark datasets** used for research and model validation—never product boundaries.

---

## Core Intelligence Areas & How DS / ML / DL Fit In

OpenSourceLens separates **objective statistical measurement** from **applied Machine Learning / Deep Learning** so insights stay honest, reproducible, and free of inflated scores:

1. **Repository Context & Community Profile** — Public repo metadata, git tags fallback, and **GitHub Discussions** (GraphQL API v4: volume, categories, answered Q&A rates, recurring community topics, engagement).
2. **Development Activity & Commit History** — Rolling 4w/12w/52w commit velocities, completed-week consistency & CV, rolling anomalies (robust MAD / z-score / Poisson), `max_ssb` permutation change-points, `7x24` UTC rhythms, diff-aware code churn, and commit landing latency.
3. **Contributors & Collaboration Ecosystem** — Identity-clean contributor mapping (`github_id` + unlinked email fallback, bots separated), multi-role counts (commits, PRs, reviews, issues, comments), Gini inequality, 11-point Lorenz deciles, Shannon entropy, bus factors (`BF50` / `BF80`), and history-gated cohort retention.
4. **Pull Request & Code-Review Lifecycle** — Separated response metrics (`TTFResp`, formal `TTFR_formal`, inline `TTFR_inline`), merge vs. abandonment rates, merge latency quantiles, Kaplan-Meier PR survival, diff-size turnaround buckets, reviewer load concentration, PR descriptions, branches, drafts, and diff stats.
5. **Issue & Backlog Intelligence** — Monthly inflow/outflow, pure issue backlog separation, timestamp-derived SLA percentiles, right-censored Kaplan-Meier survival (`S(30d)`/`S(60d)`/`S(90d)`), 5-bin backlog aging, discussion intensity, generalizable 5-class NLP categorization with calibrated confidence abstention, per-repo semantic duplicate retrieval, and unsupervised Spherical KMeans topic discovery.
6. **Release & Project Evolution** — Inter-release cadence predictability (`CV_release`), SemVer 2.0.0 adoption, pre-release commit surges (`14d` vs. prior `60d`), release dormancy, and git tags fallback.
7. **Cross-Domain Discovery & Consolidated Report** — Multi-domain diagnostic scorecard, deterministic consolidated findings, monthly cross-domain Spearman permutation tests (`B = 10,000`, `|r_AR1| > 0.40` autocorrelation guard, Benjamini-Hochberg FDR `alpha = 0.05`), Cross-Domain Discovery Explorer, and one-click Executive Intelligence Report export (`.md` and `.json`).

---

## Honest Project State: Implemented Foundation & Roadmap Status

- **Fully Implemented Architecture (Stages 1 through 6 Completed):**
  - **Phase B Dynamic Ingestion (Stage 3):** Full GitHub REST API v3 entity harvesting (commits, contributors, issues, comments, labels, assignees, reactions, pull requests, reviews, review comments, diff churn stats, branches, releases) and **GitHub Discussions** with pagination, rate-budgeting (`fast_snapshot` 10 reqs / `standard_diagnostic` 50 reqs), and automatic post-ingestion analytics enqueueing.
  - **Phase C Analytics Engine (Stage 2):** Six-domain statistical calculators (`DevelopmentActivity`, `ContributorIntelligence`, `PullRequestIntelligence`, `IssueIntelligence`, `ReleaseEvolution`, `CrossDomainSynthesis`), snapshot-isolated `AnalyticsOrchestrator`, `AnalyticsWorker`, and Analytics V2 API endpoints (`/api/v1/analytics/{owner}/{name}/...`).
  - **Interactive Workspace UI (Stage 4 & Presentation UX Polish):** Streamlined Next.js 15 App Router interface featuring 5 clean, jargon-free tabs (**Overview**, **Code Activity**, **Contributors**, **Pull Requests**, and **Issues (AI)**), live ingestion progress tracking, daily & 7×24 UTC commit rhythm visualizations, zero-`N/A` dynamic cards, and plain-English insights & recommendations.
  - **Applied Intelligence & Automatic Issue Classification (Stage 5+):** Automatic ML/NLP classification of all fetched repository open/closed issues (`GET /api/v1/analytics/{owner}/{name}/issues/classified`) into Bug Report, Feature Request, Documentation, Question, and Maintenance using `GeneralizableIssueClassifier` (plus fine-tuned DistilBERT via `/api/v1/classify`), per-repo semantic duplicate retrieval via dense vector embeddings (`all-MiniLM-L6-v2`), and auto-loaded Spherical KMeans + c-TF-IDF topic discovery.
  - **Cross-Domain Explorer & Deployment (Stage 6):** Cross-Domain Discovery Explorer (`PAIR-01..03` Spearman $r_s$, Monte Carlo permutation $p$, BH FDR $q$, AR(1) guardrails), one-click Executive Intelligence Report export (`.md` and `.json`), and a multi-container Docker Compose production stack.
- **Verification Status:** Complete suite of **414 passed, 3 skipped** automated tests spanning all migrations, models, collectors, calculators, and API routes.

---

## Quickstart: Production Multi-Container Docker Stack

OpenSourceLens provides an automated multi-container Docker Compose stack orchestrating PostgreSQL 16 Alpine, FastAPI Backend, Background AnalyticsWorker, and Next.js 15 Standalone Frontend.

```bash
# 1. Clone repository and set optional GitHub token (for 5,000 req/hr API budget)
export GITHUB_TOKEN="ghp_your_personal_access_token"

# 2. Start full production stack
docker compose up --build
```

Access the platform:
- **Interactive Workspace UI:** [http://localhost:3000](http://localhost:3000)
- **FastAPI Backend & Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **System Health Probe:** [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)

---

## Local Development Setup

### 1. Python Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r backend\requirements.txt
```

### 2. Frontend Development Server
```powershell
cd frontend
npm install
npm run dev
# Running on http://localhost:3000
```

### 3. Running Backend Services
```powershell
# Start FastAPI backend server (http://127.0.0.1:8000)
# Note: Embedded background IngestionWorker and AnalyticsWorker run automatically on startup
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Optional: Run standalone worker daemons if running in decoupled/distributed multi-process mode
.\.venv\Scripts\python.exe -m backend.app.services.analytics_worker
.\.venv\Scripts\python.exe -m backend.app.services.ingestion_worker
```

### 4. Running Tests
```powershell
# Run the complete test suite (414 unit and integration tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
