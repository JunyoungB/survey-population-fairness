# Audit cells

The two table and figure scripts read these files by default.

| File | Contents |
|---|---|
| `acs_cells.csv`, `brfss_cells.csv` | Main audits |
| `extra_models_cells.csv` | XGBoost and MLP |
| `student_t_cells.csv` | Student-t intervals with the standard and relaxed support criteria |
| `ratio_cells.csv` | Supported FPR and FNR ratios |
| `detailed_race_cells.csv` | Nine ACS race categories and the binary nonwhite contrast |
| `selection_validation_scores.csv` | Candidate scores used to apply the minimax selection rule |
| `selection_test_cells.csv` | Supported cells for each candidate in the held-out year |
| `recs_cells.csv` | Four regional RECS audits |

Each audit cell compares a group with its complement for one error metric. Additive disparities are proportions. Ratio estimates are on the original ratio scale. A blank status indicates insufficient support. A missing standard error ratio with a defined status occurs when the W-IID standard error is zero.

For cells with `assessable=False`, we leave raw and effective sample sizes blank for both the group and its complement to avoid revealing small counts directly or by subtraction from a published total.

The files retain the columns used for analysis. The survey scripts also return intermediate estimates and intervals.
