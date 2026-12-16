# W3-M1b Visual-First Master Prompt & Stitch Design Brief

> **Design Reference:** `https://linear.app` (Visual DNA only — extracted `2026-12-16` via browser subagent)
> **Tokens File:** `design_tokens.json`

---

## Copy-Paste Google Stitch Master Prompt

### a. Project Overview
Build a decision-intelligence web dashboard for **Causal Uplift & Conformal Targeting Optimizer** trained on the Criteo Uplift v2.1 RCT dataset (`13,979,592` total rows; `2,795,916` held-out test rows). The app empowers growth and retention analysts to simulate campaign targeting budgets (`5%–100%`), enforce split-conformal lower-bound uncertainty filters (`alpha = 0.10` / `0.05`) so offers only target statistically incremental customers, inspect global causal `TreeSHAP` drivers (`f0..f11`), monitor feature/CATE covariate drift (`Evidently AI` PSI & Wasserstein), and interactively score single users against the live model (`FastAPI /health`, `/score`, `/analytics/summary`, `/drift/summary`). Verified holdout metrics include: optimal `tuned_ipw_s_learner` budget at `15%` (`419,387` users, `+0.00641` uplift, `\$58,842.59` net profit, `701.53%` ROI vs `baseline_propensity` `20%` at `535.20%` ROI), conformal 90% positive cohort (`40,795` users, `+0.02909` uplift, `3,535.80%` ROI), conformal 95% positive cohort (`15,019` users, `+0.05067` uplift, `6,233.17%` ROI), top causal `TreeSHAP` driver `f2` (`0.04179`), and drift detection cleanly separating `clean_val_vs_test_holdout` (`0.0` drift share, `recalibration_recommended = false`) from `simulated_covariate_shift` (`0.3846` drift share, `recalibration_recommended = true`).

### b. Visual Language
Adopt an architectural dark-mode aesthetic anchored in `#08090A` obsidian canvas and `#0D0E10` elevated bento cards separated by `1px solid rgba(255, 255, 255, 0.10)` hairline borders with zero drop shadows. Typography uses `'Inter Variable', system-ui, sans-serif` with tight heading tracking (`-0.025em`) and two-tone contrast (`#F7F8F8` primary lead text paired with `#8A8F98` secondary labels), plus monospace metrics (`tabular-nums`). Reserve high-saturation accents strictly for signal clarity: `#5E6AD2` / `#9EA8FF` indigo for causal uplift curves and conformal confidence ribbons, `#E4F222` electric lime for profit-optimal targeting highlights and peak KPI badges, `#26B5CE` teal for healthy/clean verification states, and `#F25F5C` coral exclusively for drift-alert (`recalibration_recommended = true`) warnings. Primary actions use inverted pill buttons (`#FFFFFF` fill, `#08090A` text, `9999px` radius); secondary actions use translucent dark bordered pills (`rgba(255, 255, 255, 0.06)`).

### c. Page-by-Page UI Plan
1. **Top Header + Global Sidebar Control Rail (`280px`):**
   - Translucent dark header (`72px`) displaying title, active model badge (`tuned_ipw_s_learner`), API status dot (`GET /health`), and dataset scale pill (`2.80M Holdout`).
   - Sidebar controls: Targeting Budget slider (`5%–100%`, default `15%`), Conversion Value (`\$25.00`), Offer Cost (`\$0.02`), Conformal Confidence Filter (`None` / `90% Lower > 0` / `95% Lower > 0`), and Drift Scenario toggle (`Clean Holdout` vs `Simulated +1.5 std Shift`).
2. **Overview KPI Strip + Tab 1: Budget-vs-ROI & Conformal Simulator:**
   - 4-column hairline bento KPI strip: Targeted Users, Realized Incremental Uplift, Net Profit (`\$`), Campaign ROI (`%`).
   - Dual-panel interactive Plotly section: left chart compares Net Profit & ROI% across `5%–100%` budgets (`tuned_ipw_s_learner` vs `baseline_propensity` vs `conformal_90_lower_ranked`); right chart renders sorted individual CATE point estimates with shaded `90%` & `95%` conformal error ribbons from the `50,000`-row stratified sample (`test_scored_sample_50k.parquet`).
3. **Tab 2: Causal `TreeSHAP` Uplift Drivers:**
   - Horizontal ranked bar chart of all 12 Criteo features (`f2, f0, f6, f8, f3, ...`) showing `mean(|phi_T=1 - phi_T=0|)` (`10,000` sample), paired with directional signed-impact pills (`+` green/teal vs `-` muted slate).
4. **Tab 3: `Evidently AI` Drift Monitor (`PSI` & `Wasserstein`):**
   - Status banner dynamically reflecting `recalibration_recommended` (`Clean: 0.0% drifted` in teal vs `Alert: 38.5% drifted` in coral), plus grouped feature drift bar charts comparing `PSI` and `Wasserstein` against the `0.10` threshold.
5. **Tab 4: Live User Scoring Playground (`POST /score` / Local Bundle Fallback):**
   - Editable 12-feature slider/input grid (`f0..f11`) with preset high-uplift vs negative-uplift customer profiles, instant `POST /score` execution (with seamless local bundle fallback when offline), displaying point CATE, `[lower, upper]` interval gauge, and targeted Offer / Hold decision badge.

### d. Component Specs
- **Bento KPI Cards:** Background `#0D0E10`, border `1px solid rgba(255,255,255,0.10)`, radius `12px`, padding `20px`, label `12px` uppercase `#8A8F98`, KPI figure `28px` `#F7F8F8` `tabular-nums`, delta pill `6px` radius.
- **Data-Viz Surfaces (Plotly):** `paper_bgcolor: "#0D0E10"`, `plot_bgcolor: "#0D0E10"`, subtle gridlines `rgba(255,255,255,0.07)`, causal line `#9EA8FF`, baseline dashed `#8A8F98`, profit peak marker `#E4F222`.
- **Interactive Controls & Badges:** Primary CTA `#FFFFFF` pill (`height: 40px`, `border-radius: 9999px`), status pills (`height: 25px`, `border-radius: 6px`, `Beta`/`Model` tint `rgba(94,106,210,0.18)` with `#9EA8FF` text).

### e. Build Instructions for Stitch
Design this application cleanly across all four views using exact dark-mode `#08090A` / `#0D0E10` surfaces, `Inter Variable` typography, `1px` hairline bento grids, and full accessibility contrast (`>= 4.5:1`). Ensure zero placeholder data—bind every chart and KPI directly to the project's verified Criteo analytics, conformal bounds, TreeSHAP attributions, and drift metrics. Now analyze the design reference link visually, then begin building the UI in Stitch immediately without asking any clarifying questions.
