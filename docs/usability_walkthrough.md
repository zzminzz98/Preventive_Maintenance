# Usability & Stakeholder Walkthrough Log (NFR-06)

- **Date:** 2026-12-20
- **Reviewer Role:** (e.g., Capstone Supervisor / Peer / Maintenance Engineer)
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
| Advisory & saturation clarity | | | |
| Risk-tier filtering & sorting | | | |
| Feature importance readability | | | |
| Overall decision-support trust | | | |

## Limitations & Follow-Up Items

- [ ] Format top-3 feature percentages cleanly in the dashboard table (avoid raw JSON display).
- [ ] Add CSV export of filtered advisory results for offline review.