# Phase 1 Audit Report — Adaptive AI Data Scientist

**Audit Date:** 2026-12-06  
**Branch Audited:** `main` (`a4e4fb2 Initial project upload`)  
**Workspace:** `c:\adaptive-ai-data-scientist`  
**Audit Mode:** Read-only code, environment, dependency, and live UI inspection (no existing repo files modified).

---

## 1. Repository Inventory & Discrepancies Found

| Item | Expected / Referenced | Observed in Workspace |
| :--- | :--- | :--- |
| README | `README.md` | Misnamed [READNE.md](file:///c:/adaptive-ai-data-scientist/READNE.md) (33 lines) |
| App entry point | `app/main.py` | [app/main.py](file:///c:/adaptive-ai-data-scientist/app/main.py) (327 lines, monolithic) |
| Datasets | `datasets/order_items.csv`, others | `datasets/order_items.csv` is **not present** in the repo. Present datasets: [titanic.csv](file:///c:/adaptive-ai-data-scientist/datasets/titanic.csv) (891 rows × 12 cols) and [house-prices.csv](file:///c:/adaptive-ai-data-scientist/datasets/house-prices.csv) (128 rows × 8 cols) |
| Before screenshots | `docs/screenshots/before/` | `docs/` did not exist on `main`; 3 prior dark-mode screenshots exist in [screenshots/](file:///c:/adaptive-ai-data-scientist/screenshots) |
| Notebooks | `notebooks/` | [day-1.ipynb](file:///c:/adaptive-ai-data-scientist/notebooks/day-1.ipynb) (modified locally only in kernelspec metadata `venv` → `venv (3.13.5)`) |
| Models folder | `models/` | Empty directory |
| Config | `.streamlit/config.toml` | Missing |
| Tests | `tests/` | Missing (0 tests) |

### Open Pull Request Inspection (Read-Only)
- **PR #1:** `https://github.com/pranjal-glitch/adaptive-ai-data-scientist/pull/1` by `netlify-coding[bot]` (*"Add Windows platform marker to pywinpty in requirements.txt to fix Netlify build"*).
- **Change:** `requirements.txt` line 114 changed from `pywinpty==3.0.3` to `pywinpty==3.0.3; sys_platform == "win32"`.
- **Key note in PR #1:** Netlify builds static/serverless sites and cannot host a long-lived Streamlit Python server (`app/main.py`), so fixing `pywinpty` alone does not make Netlify a viable host.

---

## 2. Code & ML Audit

### 2.1 Architecture & Data Flow
[app/main.py](file:///c:/adaptive-ai-data-scientist/app/main.py) is a single 327-line script with no helper modules and no separation between UI and logic:
1. **Lines 10–67:** Renders sidebar summary, title, `Industrial Applications`, ASCII `System Architecture`, and `Scalability Features` above the primary workflow.
2. **Lines 69–76:** `st.file_uploader("Upload your dataset (CSV format)", type="csv")` followed immediately by unguarded `df = pd.read_csv(uploaded_file)`.
3. **Lines 78–96:** Renders `df.head()` and raw `st.write(df.columns)`, `st.write(df.dtypes)`, `st.write(df.isnull().sum())`.
4. **Lines 98–125:** `"AI Dataset Insights"` — static `if/else` warnings on total missing count and `rows > 10000`.
5. **Lines 127–152:** `"Dataset Visualization"` — histogram via Matplotlib for a user-selected `float64`/`int64` column.
6. **Lines 154–175:** `"Target Selection"` & `"Task Detection"` — `st.selectbox("Select Target Column", df.columns)` defaulting to column 0, followed by heuristic task classification.
7. **Lines 177–211:** Static markdown lists for `"Recommended Models"` and `"Preprocessing Suggestions"`.
8. **Lines 213–314:** Automatic `dropna()`, numeric-only filtering, `train_test_split(test_size=0.2, random_state=42)`, single-model training (`RandomForestClassifier` or `LinearRegression`), evaluation (`accuracy_score` or `mean_squared_error`), and classification-only feature importance.
9. **Lines 316–327:** Static `"Future Scope"` section rendered unconditionally at the bottom.

### 2.2 Libraries Imported vs. Installed
- **Actually imported in `app/main.py` (lines 1–8):** `streamlit`, `pandas`, `matplotlib.pyplot`, `sklearn` (`model_selection`, `ensemble`, `linear_model`, `metrics`).
- **Installed in `venv` (`Python 3.13.5`) & listed in `requirements.txt` but unused by the app:** `altair==6.1.0`, `numpy==2.4.4` (used transitively), `openai==2.37.0`, `google-genai==2.3.0`, `google-ai-generativelanguage==0.6.15`, `google-api-python-client==2.196.0`, `jupyter`, `jupyterlab`, `notebook`, `uvicorn`, `starlette`, `pywinpty==3.0.3`.
- **Missing despite being recommended in UI:** `xgboost` is **not** in `requirements.txt` and **not** installed (`No module named 'xgboost'`).

### 2.3 Claimed vs. Working Features
| Claimed Feature (`READNE.md` / UI) | Actual Status in `app/main.py` |
| :--- | :--- |
| "Automatic dataset analysis" | **Partial:** Basic shape/dtypes/null counts; crashes on empty or non-UTF-8 CSVs. |
| "AI Dataset Insights" | **Misleading / Rule-based:** 2 hardcoded `if/else` checks (`missing_values > 0`, `rows > 10000`). No AI/LLM or statistical profiling. |
| "Intelligent model recommendation" | **Fake / Hardcoded:** Static 3-item bullet lists unrelated to data characteristics; recommends `XGBoost Regressor` (not installed) and `Logistic Regression`/`Decision Tree`/`Random Forest Regressor` (never trained). |
| "Performs preprocessing analysis" / "Automated ML pipeline" | **Broken:** No imputation, no scaling, no encoding, no `sklearn.pipeline.Pipeline` or `ColumnTransformer`. Drops all non-numeric columns and drops every row with any missing value. |
| "Handles classification and regression" | **Partial & Broken for string targets:** Rejects all non-numeric targets (`"Target column must be numeric for current ML pipeline."`). |
| "Modular ML pipeline" | **False:** Everything is inline in [app/main.py](file:///c:/adaptive-ai-data-scientist/app/main.py). |
| "Feature importance analysis" | **Classification only:** Shown only for `RandomForestClassifier`; nothing for regression, and ID columns inflate importance (`PassengerId` = `0.2658` on Titanic). |

### 2.4 Verification of Observations 1–8
1. **Model recommendations are hardcoded (XGBoost recommended but absent from `requirements.txt`):** **CONFIRMED.** [app/main.py:179-193](file:///c:/adaptive-ai-data-scientist/app/main.py#L179-L193) prints static bullet lists; `xgboost` is absent from [requirements.txt](file:///c:/adaptive-ai-data-scientist/requirements.txt) and fails `import xgboost` in `venv`.
2. **Only `RandomForestClassifier` and `LinearRegression` are trained:** **CONFIRMED.** [app/main.py:6-7](file:///c:/adaptive-ai-data-scientist/app/main.py#L6-L7), [L234](file:///c:/adaptive-ai-data-scientist/app/main.py#L234), [L283](file:///c:/adaptive-ai-data-scientist/app/main.py#L283) only ever instantiate those two classes.
3. **`dropna()` is used; non-numeric columns are dropped; categorical targets are not encoded:** **CONFIRMED.** [app/main.py:213-217](file:///c:/adaptive-ai-data-scientist/app/main.py#L213-L217) keeps only `['int64', 'float64']` and drops rows with any `NaN` (shrinking `titanic.csv` from **891 → 714 rows** and dropping `Sex`, `Embarked`, `Cabin`, `Name`, `Ticket`). Lines [219-220](file:///c:/adaptive-ai-data-scientist/app/main.py#L219-L220) and [310-314](file:///c:/adaptive-ai-data-scientist/app/main.py#L310-L314) reject non-numeric targets (verified live on `titanic.csv` target `Name` and `house-prices.csv` target `Brick`).
4. **Regression is evaluated with MSE only:** **CONFIRMED.** [app/main.py:8](file:///c:/adaptive-ai-data-scientist/app/main.py#L8), [L289-308](file:///c:/adaptive-ai-data-scientist/app/main.py#L289-L308) computes only `mean_squared_error` and applies an unscaled `mse < 100` threshold (so `house-prices.csv` target `Price` yields `MSE = 254,738,265.98` and always warns `"Regression model performance can be improved."`).
5. **Target selectbox defaults to the first column, and training runs automatically on every Streamlit rerun (no button, no caching):** **CONFIRMED.** [app/main.py:156-159](file:///c:/adaptive-ai-data-scientist/app/main.py#L156-L159) has no `index=` or smart default; there is no `st.button`, `st.form`, `@st.cache_data`, or `@st.cache_resource`. Even changing the visualization histogram dropdown triggers full data parsing and model training.
6. **No ID-like column or unsuitable-target detection:** **CONFIRMED.** Uploading `titanic.csv` defaults target to `PassengerId` (Regression, `MSE = 69,461.07`); uploading `house-prices.csv` defaults target to `Home` (Regression, `MSE = 1,513.64`); uploading our 50,000-row synthetic `large_sample.csv` defaults target to `order_item_id`. Even when predicting `Survived` on Titanic, `PassengerId` stays in `X` and gets `0.2658` importance (`Accuracy = 0.6503` in live UI / `0.6643` with fixed seed 42).
7. **"AI Dataset Insights" and "Preprocessing Suggestions" are rule-based vs. LLM API; secret scan:** **CONFIRMED rule-based; 0 secrets found.** [app/main.py:98-125](file:///c:/adaptive-ai-data-scientist/app/main.py#L98-L125) and [L195-211](file:///c:/adaptive-ai-data-scientist/app/main.py#L195-L211) use plain Python conditionals with zero calls to `openai` or `google-genai`. `git grep` and `git log -p --all` across all files and commit `a4e4fb2` found **no hardcoded API keys, tokens, or secrets** (only package names in `requirements.txt` and `#sk-container-id-1` CSS in `notebooks/day-1.ipynb`).
8. **Datetime strings (`created_at`) are not parsed; pandas 3 `str` dtype bug:** **CONFIRMED.** No `pd.to_datetime` exists anywhere. Moreover, under `pandas==3.0.3`, string columns have `<StringDtype(na_value=nan)>` (`str`), **not** `"object"`. Verified in Python: `df['Brick'].dtype == 'object'` is **`False`**, and `created_at` with 10+ unique timestamps evaluates `== 'object'` as `False` and `nunique() < 10` as `False` at [app/main.py:163-173](file:///c:/adaptive-ai-data-scientist/app/main.py#L163-L173), **misclassifying string/datetime targets like `Name` and `created_at` as "Regression Problem Detected"** before failing at line 312.

### 2.5 Additional Bugs (File & Line Numbers)
- [app/main.py:76](file:///c:/adaptive-ai-data-scientist/app/main.py#L76): `pd.read_csv(uploaded_file)` has no `try/except`, exposing raw stack traces on empty or malformed files.
- [app/main.py:89-96](file:///c:/adaptive-ai-data-scientist/app/main.py#L89-L96): `st.write(df.columns)`, `st.write(df.dtypes)`, and `st.write(df.isnull().sum())` render single-column tables headed `"0"` with scrollable clipped rows.
- [app/main.py:129-131](file:///c:/adaptive-ai-data-scientist/app/main.py#L129-L131) & [L213-215](file:///c:/adaptive-ai-data-scientist/app/main.py#L213-L215): `select_dtypes(include=['float64', 'int64'])` misses `int32`, `float32`, nullable `Int64`/`Float64`, and `bool` columns.
- [app/main.py:140-146](file:///c:/adaptive-ai-data-scientist/app/main.py#L140-L146): `fig, ax = plt.subplots()` is never closed with `plt.close(fig)`, leaking Matplotlib figures on every rerun.
- [app/main.py:225-230](file:///c:/adaptive-ai-data-scientist/app/main.py#L225-L230): No `stratify=Y` for classification, no check for single-sample classes or `len(numeric_df) < 5` (headers-only/tiny files), and no check that `X.shape[1] > 0`.
- [app/main.py:234](file:///c:/adaptive-ai-data-scientist/app/main.py#L234): `RandomForestClassifier()` has no `random_state` set, making UI accuracy non-deterministic across reruns.
- [notebooks/day-1.ipynb:486-510](file:///c:/adaptive-ai-data-scientist/notebooks/day-1.ipynb#L486-L510): Cell 19 assigned the class `model = RandomForestClassifier` without `()`, causing `AttributeError` in cell 20; cell 26 overwrote `model = df`.

---

## 3. UI & UX Audit (Playwright Headless Chrome)

Tested against live Streamlit `1.57.0` (`http://localhost:8501`) across `1440x900` (desktop), `768x1024` (tablet), and `375x812` (mobile), in both Dark and Light themes, using `titanic.csv`, `house-prices.csv`, a 50,000×7 synthetic `large_sample.csv` (with `order_item_id` and `created_at`), and malformed inputs (`empty.csv`, `headers_only.csv`, `not_a_csv.txt`, `corrupt_utf8.csv`).

### Visual & Responsive Findings
- **Marketing clutter pushes the tool below the fold:** On `1440x900` landing ([desktop_1440x900_landing_dark.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_landing_dark.png), [desktop_1440x900_landing_light.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_landing_light.png)), `uploaderTop = 1255px` (`> 900px` viewport height). Users must scroll past `Industrial Applications`, a vertical ASCII `System Architecture` diagram, and `Scalability Features` just to reach the CSV uploader.
- **Narrow layout & clipped tables:** Because `st.set_page_config(layout="wide")` is missing, main content is locked to `736px` on `1440x900`. In `Dataset Preview` ([desktop_1440x900_titanic_info_tables.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_info_tables.png)), columns beyond `Age` (`SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`) are clipped inside horizontal table scrolling; at `375x812` ([mobile_375x812_titanic_tables.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/mobile_375x812_titanic_tables.png)) only 4 columns fit and `Name` strings are truncated. No page-level `scrollWidth > innerWidth` overflow occurred (`horizontalOverflow: false` at all 3 viewports).
- **Table headers labelled `"0"` & clipped rows:** `Column Names`, `Data Types`, and `Missing Values` render as single-column dataframes with header `"0"`, and rows after `Age` are clipped behind internal vertical scrolling.
- **White Matplotlib figure on Dark theme:** In Dark mode ([desktop_1440x900_titanic_chart_dark.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_chart_dark.png), [mobile_375x812_titanic_chart.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/mobile_375x812_titanic_chart.png)), `df[selected_column].hist()` renders a stark `#ffffff` rectangle with black borders/ticks on `#0e1117` (`rgb(14, 17, 23)`). Note: on the default `PassengerId` histogram, the bins form a flat uniform block.
- **Deploy button & Streamlit chrome:** The `Deploy` button is visible in the top-right toolbar across all views (`hasDeployButton: true`).
- **Heading hierarchy & typography:** Sidebar `H1` is `24px`, main `H1` is `44px`, and all 13 section `H2` headings are `36px` with zero `H3` sub-levels or visual grouping (cards/tabs/columns), stretching `titanic.csv` output to `5,889px` scroll height (`5,397px` on mobile).
- **Loading states & error handling:**
  - `titanic.csv` upload & auto-train took `1.80s`; `large_sample.csv` (50k rows) upload & auto-train took `1.69s` (plus `2.61s` when switching target to `created_at`), with only Streamlit's subtle top-right `Running...` indicator and no explicit spinner or progress feedback.
  - `empty.csv` (0 bytes) crashed with an unhandled `pandas.errors.EmptyDataError: No columns to parse from file` traceback ([desktop_1440x900_error_empty_csv.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_empty_csv.png)).
  - `corrupt_utf8.csv` crashed with an unhandled `UnicodeDecodeError` traceback.
  - `headers_only.csv` (0 data rows) did not crash only because all columns were `object`/empty, silently falling through to `"No numeric columns available"` and `"Target column must be numeric"` ([desktop_1440x900_error_headers_only.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_headers_only.png)).
  - `not_a_csv.txt` was blocked client-side by `st.file_uploader(type="csv")` with `"Error: text/plain files are not allowed."` ([desktop_1440x900_error_non_csv.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_non_csv.png)).

### Captured Audit Screenshots (`docs/screenshots/audit/`)
- [desktop_1440x900_landing_dark.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_landing_dark.png) & [desktop_1440x900_landing_light.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_landing_light.png)
- [desktop_1440x900_titanic_info_tables.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_info_tables.png) & [desktop_1440x900_titanic_info_light.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_info_light.png)
- [desktop_1440x900_titanic_chart_dark.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_chart_dark.png) & [desktop_1440x900_titanic_chart_light.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_chart_light.png)
- [desktop_1440x900_titanic_survived_perf.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_titanic_survived_perf.png)
- [tablet_768x1024_titanic_top.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/tablet_768x1024_titanic_top.png) & [tablet_768x1024_titanic_tables.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/tablet_768x1024_titanic_tables.png)
- [mobile_375x812_titanic_top.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/mobile_375x812_titanic_top.png), [mobile_375x812_titanic_tables.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/mobile_375x812_titanic_tables.png), & [mobile_375x812_titanic_chart.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/mobile_375x812_titanic_chart.png)
- [desktop_1440x900_error_empty_csv.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_empty_csv.png), [desktop_1440x900_error_non_csv.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_non_csv.png), [desktop_1440x900_error_corrupt_utf8.png](file:///c:/adaptive-ai-data-scientist/docs/screenshots/audit/desktop_1440x900_error_corrupt_utf8.png)

---

## 4. Deployment & Dependency Audit

1. **Bloated `requirements.txt` (155 lines) & install failure:**
   - Creating a fresh venv in our scratch path and running `pip install -r requirements.txt` **failed** (`OSError: [Errno 2] No such file or directory` due to Windows MAX_PATH inside `@jupyter-widgets/jupyterlab-manager`).
   - Current `venv\Lib\site-packages` footprint is **901.9 MB** due to JupyterLab, `openai`, `google-genai`, `grpcio`, `debugpy`, etc.
   - **Linux build blocker:** `pywinpty==3.0.3` (line 114) has no Linux wheel and fails on Linux hosts (Streamlit Community Cloud / Hugging Face Spaces / Netlify).
2. **Minimal Runtime Dependencies:**
   - Only `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `altair` (already a core dependency of `streamlit==1.57.0`) are needed for the app (plus `pytest` in `requirements-dev.txt` or optional testing).
3. **Python Version Compatibility:**
   - Verified package metadata: `pandas==3.0.3`, `numpy==2.4.4`, `scikit-learn==1.8.0`, and `scipy==1.17.1` all declare `Requires-Python: >=3.11` (compatible with **Linux + Python 3.12** target). Local `venv` uses Python `3.13.5`.
4. **Entry Path & Import Risks on Refactor:**
   - Running `streamlit run app/main.py` from repo root puts `app/` on `sys.path[0]`, not repo root. When splitting logic into modules (`src/` or `app/core/`), imports must either live under `app/` or ensure repo root is on `sys.path` (or run cleanly from repo root with `streamlit run app/main.py` without `ModuleNotFoundError`).
5. **Memory & File-Size Risks (~1 GB RAM budget):**
   - No `server.maxUploadSize` limit in `.streamlit/config.toml` (defaults to 200 MB).
   - No row-count / high-cardinality feature cap (one-hot encoding a high-cardinality ID/text column like `Name` or `Ticket` on 40k+ rows creates a 40k×40k matrix that can OOM a 1 GB container).
   - Training runs on every rerun without caching (`@st.cache_data` / `@st.cache_resource`), and Matplotlib figures are never closed (`plt.close(fig)`).
