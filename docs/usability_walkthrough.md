Usability walkthrough
 · MD
# Usability & Stakeholder Walkthrough Log (NFR-06)
 
- **Date:** 2026-12-20
- **Reviewer Role:** Developer (structured self-review). No external reviewer took part; a stakeholder trial was not required by the supervisor (Dr Mehdi).
- **System Version:** `1.0.0` (`src/dashboard_web.py` + FastAPI `/predict/batch`)
- **Dataset:** NASA C-MAPSS `FD001` (100 test engines, latest cycle per unit)
 
## Tasks Evaluated
 
1. Locate the advisory disclaimer, ~RMSE uncertainty note, and 125-cycle saturation warning.
2. Filter the fleet table to `Red` and `Yellow` risk tiers and sort by urgency.
3. Inspect a high-priority engine's `predicted_rul`, `recommended_action`, and top contributing feature(s).
4. Explain whether an engine near 125 cycles guarantees long remaining life.
 
## Observations & Feedback
 
| Area | Rating (1–5) | Feedback / Observation | Action / Status |
| :--- | :---: | :--- | :--- |
| Advisory & saturation clarity | 4 | The advisory banner and the 125-cycle saturation note sit at the top of the page and are found immediately. The note is plain text above the table, so it is not repeated next to a large predicted RUL value, and a quick reader could miss it for engines near 125. | Consider a short caption beside predicted RUL values at or near 125. Open. |
| Risk-tier filtering & sorting | 4 | Tier filter and sort options work as expected, and Red engines appear first by default. Summary cards (Red, Yellow, Green, mean predicted RUL) give the fleet picture at a glance. No search by engine number. | Add engine-ID search if time allows. Open. |
| Feature importance readability | 2 | The top-feature column shows raw structured text (feature name and share) rather than a cleanly formatted label, which is harder to read than the other columns. | Format top-3 features and percentages as readable text. Open (see follow-up list). |
| Overall decision-support trust | 3 | The uncertainty band (plus or minus RMSE), recommended action and out-of-range warnings support a cautious reading of each prediction. The tool reads as advisory, which is appropriate. Trust is limited by the absence of a plain-language explanation of the band for non-technical users. | Add a one-line help text for the uncertainty band. Open. |
 
## Limitations & Follow-Up Items
 
- **Limitation:** This is a self-review by the developer, so it is subject to familiarity bias. It does not replace testing with maintenance planners.
- **Limitation:** The prototype uses FD001 benchmark data only and has not been evaluated with real fleet users.
- [ ] Format top-3 feature percentages cleanly in the dashboard table (avoid raw JSON display).
- [ ] Add CSV export of filtered advisory results for offline review.
- [ ] Add a short help text explaining the uncertainty band.