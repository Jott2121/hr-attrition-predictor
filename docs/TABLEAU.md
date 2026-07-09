# Building the Attrition Dashboard in Tableau

The Streamlit app (`streamlit run app/streamlit_app.py`) is the primary interactive dashboard. For reviewers who prefer Tableau, this repo ships a clean, Tableau-ready CSV at `tableau/attrition_scored.csv` and the recipe below.

## Generate the CSV

```bash
python -m src.train           # trains + calibrates, selects on Brier score
python -m src.export_tableau  # writes out-of-fold scores + intervention economics
pytest tests/test_calibration.py   # the gate: refuses to bless a lying CSV
```

Run the gate before you build anything. It is there because a chart cannot tell you it is lying.

## What the columns mean

| Column | Type | Purpose |
|---|---|---|
| `predicted_attrition_probability` | Number (decimal) | **Calibrated** and **out-of-fold**. A value of 0.30 means 30 of 100 such employees actually left. |
| `risk_decile` | Dimension (1–10) | 10 = riskiest tenth. Use this to talk about relative risk without leaning on the absolute number. |
| `actual_attrition` | Number (0/1) | Ground truth, for observed-vs-predicted comparison |
| `annual_salary` | Number | `MonthlyIncome × 12` |
| `replacement_cost` | Number | What losing this person costs. 0.75× salary; 1.5× for leadership roles. |
| `breakeven_probability` | Number | The risk level above which intervening pays for itself, **for this employee**. |
| `risk_vs_breakeven` | Number | `probability ÷ breakeven`. At or above 1.0 = act. |
| `intervention_ev` | Number | Expected dollars saved (negative = intervening destroys value) |
| `action_band` | Dimension | Monitor / Watch / Act |
| `tenure_bucket`, `comp_bucket` | Dimension | Pre-bucketed for easier viz |
| All original features | Various | Level, role, department, OverTime, etc. |

### Two things this CSV will not let you do

**It will not let you plot a mean predicted probability against the observed attrition rate and have them disagree.** They now match (1.00×). An earlier version of this export shipped probabilities averaging 0.356 against an observed base rate of 0.161. Those two tiles side by side in a KPI strip would have ended a readout.

**It will not let you claim accuracy the model does not have.** Every score is out-of-fold: each employee was scored by a model trained on folds that excluded them. The previous export scored 80% of its rows in-sample, inflating apparent ROC-AUC from 0.802 to 0.861.

## Why the business logic lives in Python, not in Tableau

`breakeven_probability`, `intervention_ev`, and `action_band` are computed in `src/economics.py` and arrive as columns. They are *not* Tableau calculated fields, and that is deliberate.

Logic in the BI layer cannot be unit-tested, cannot be code-reviewed, and silently forks the moment someone duplicates the workbook. Logic in `src/economics.py` has tests asserting that all three bands are reachable, and that a cheap-to-replace employee and an expensive one at identical risk land in different bands. Keep Tableau thin. Push computation upstream to where it can be verified.

The corollary: when a VP asks "why is this person flagged?", the answer is a function you can open, not a formula buried in a workbook.

## Calculated fields to create in Tableau

Only these. Everything else is already a column.

| Name | Formula | Notes |
|---|---|---|
| `Observed Attrition Rate` | `AVG([Actual Attrition])` | Format as % |
| `Mean Predicted Probability` | `AVG([Predicted Attrition Probability])` | Format as % |
| `Model Calibration` | `AVG([Predicted Attrition Probability]) / AVG([Actual Attrition])` | Should read 1.00. If it drifts, stop. |
| `Act List Size` | `SUM(IF [Action Band] = "Act" THEN 1 ELSE 0 END)` | |
| `Net Value of Acting` | `SUM(IF [Action Band] = "Act" THEN [Intervention Ev] ELSE 0 END)` | Format as currency |
| `Leavers Captured` | `SUM(IF [Action Band] = "Act" THEN [Actual Attrition] ELSE 0 END) / SUM([Actual Attrition])` | Format as % |

## Six views to build

### 1. KPI strip (top)

| Tile | Field | Why |
|---|---|---|
| Workforce size | `COUNT([Actual Attrition])` | context. The export carries no employee identifier, by design — see below. |
| Observed attrition rate | `Observed Attrition Rate` | the truth |
| Model calibration | `Model Calibration` | reads 1.00×; proves the numbers are honest |
| On the Act list | `Act List Size` | the workload you are proposing |
| Net value of acting | `Net Value of Acting` | the business case, in dollars |

Do **not** put `Mean Predicted Probability` on the strip as a standalone tile. It invites a comparison against the observed rate that means nothing to a non-technical viewer. It belongs inside the calibration view, next to the thing it is supposed to match.

### 2. Calibration curve — the honesty view
- **Columns:** `risk_decile`
- **Rows:** `Mean Predicted Probability` and `Observed Attrition Rate` (dual axis, synchronized)

Two lines that track each other. Put this on the dashboard, not in an appendix. It is the view that earns the right to show the other five.

### 3. Risk versus value — the view that justifies the bands
- **Columns:** `AVG(Predicted Attrition Probability)`
- **Rows:** `AVG(Annual Salary)`
- **Color:** `action_band` (Monitor grey, Watch amber, Act red)
- **Detail:** `JobRole` and `comp_bucket`

Detail is a role-and-band pairing rather than an employee, because `attrition_scored.csv` deliberately carries no identifier: `basic_clean` drops `EmployeeNumber` as a non-predictive column, and nothing puts it back. The effect is that this view cannot plot a named person's attrition score even by accident.

The Act region is a curve, not a horizontal line. That is the whole argument: a $120k director is worth acting on at 16% risk; a $40k technician is not worth acting on until 45%. A flat 0.30/0.60 cut cannot express that, which is why the old bands were wrong.

### 4. Attrition by job role
- **Rows:** `JobRole`, sorted descending
- **Columns:** `Observed Attrition Rate` and `Mean Predicted Probability` side by side
- Reference line at the overall observed rate.

Showing both is the point: where they diverge, either the model is finding something the raw rate hides, or it is wrong. Both are worth a conversation.

### 5. OverTime × JobSatisfaction heatmap
- **Rows:** `OverTime` · **Columns:** `JobSatisfaction` (1–4) · **Color:** `Observed Attrition Rate`

The darkest cell is OverTime = Yes × JobSatisfaction = 1. This single view usually tells the whole story.

### 6. Where the Act list lives — aggregated, never named
- **Rows:** `Department` / `JobRole`
- **Columns:** `Act List Size`, `Net Value of Acting`, `AVG(Risk Vs Breakeven)`
- Filter: `action_band` = Act

## Filters

`Department` (multi-select) · `JobRole` (multi-select) · `action_band` (radio) · `tenure_bucket` (multi-select) · `risk_decile` (range)

## Notes on responsible use

- **Predicted probability is a calibrated estimate, not a fact about a person.** Label it as predicted everywhere it appears.
- **Do not plot predictions against named individuals** in a shared dashboard. View 6 aggregates to department and role for exactly this reason. Individual scores belong with the manager who has authorization and context, not on a wall monitor.
- **The Act list is a budget decision, not a performance judgment.** An employee lands there because they are expensive to replace and at elevated risk. Nothing in the score says anything about how well they do their job.
- **The cost model excludes 40.9% of leavers by design.** Employees in `Monitor` are cheap enough to replace that intervening loses money at current assumptions. That is a defensible position and an uncomfortable one. Be ready to defend it, or change `INTERVENTION_COST_USD` and `INTERVENTION_EFFECTIVENESS` in `src/economics.py` and rerun. The assumptions live in one place so they can be argued with.

**Power BI and Looker work identically** — the same CSV, the same six views.
