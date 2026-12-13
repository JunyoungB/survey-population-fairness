# From Survey Rows to Population Claims: Design-Aware Fairness Audits for Survey-Derived Benchmarks

**Junyoung Byun**<sup>1</sup>, **Taeyoung Yu**<sup>2</sup>  
<sup>1</sup> Department of Applied Statistics, Chung-Ang University  
<sup>2</sup> School of Civil Engineering, The University of Queensland  

*Accepted to the AAAI-27 Special Track on AI for Social Impact (AISI)*

[Paper PDF](paper/From_Survey_Rows_to_Population_Claims.pdf) | [Supplement PDF](paper/From_Survey_Rows_to_Population_Claims_Supplement.pdf) | [Main Code](main_code/) | [Supplementary Code](supplement_code/) | [Audit Cells](cell_outputs/)

---

## Overview

Fairness results from survey-derived benchmarks are often generalized from held-out test rows to the population represented by the survey. Such population claims require person weights and uncertainty matched to the released survey design.

This repository accompanies the AAAI-27 AISI paper and provides the paper, full technical supplement, audit code, and cell-level audit outputs for the **three-view audit**:

- **U-IID**: Unit weights with row-IID covariance (unweighted row-level diagnostic).
- **W-IID**: Person weights with row-IID covariance (isolates person-weighting shifts from design covariance).
- **W-Design**: Person weights with survey covariance matched to the released replicate weights or stratum/cluster design (supports inference for the target population).

Across four American Community Survey (ACS) tasks in five states and two Behavioral Risk Factor Surveillance System (BRFSS) tasks in six states, the code reproduces all main tables and figures as well as the supplementary robustness checks (additional classifiers, Student-*t* intervals, ratio disparities, detailed race categories, finite-population simulations, model selection, equalized-odds postprocessing, and Residential Energy Consumption Survey regional audits).

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`paper/From_Survey_Rows_to_Population_Claims.pdf`](paper/From_Survey_Rows_to_Population_Claims.pdf) | Camera-ready main paper (AAAI-27 AISI) |
| [`paper/From_Survey_Rows_to_Population_Claims_Supplement.pdf`](paper/From_Survey_Rows_to_Population_Claims_Supplement.pdf) | Full technical supplement (Appendices A–E) |
| [`main_code/`](main_code/) | Main ACS and BRFSS three-view audit pipeline and figure/table scripts ([README](main_code/README.md)) |
| [`supplement_code/`](supplement_code/) | Supplementary extensions, RECS audits, model selection, equalized-odds postprocessing, and finite-population simulations ([README](supplement_code/README.md)) |
| [`cell_outputs/`](cell_outputs/) | Cell-level audit outputs and validation scores used by the table and figure scripts ([README](cell_outputs/README.md)) |
| [`LICENSE`](LICENSE) | MIT License for the research code |

---

## Installation

Run all commands from the repository root with **Python 3.11**. Exact reproduction of the random forest models uses `scikit-learn==1.7.2` as pinned in the requirements files.

For the main paper scripts:

```bash
python -m pip install -r main_code/requirements.txt
```

For all main and supplementary scripts (adds `xgboost-cpu` and `fairlearn`):

```bash
python -m pip install -r supplement_code/requirements.txt
```

---

## Quick Start: Tables and Figures from Audit Cells

The repository includes the cell-level outputs in [`cell_outputs/`](cell_outputs/), so all main tables and empirical figures can be regenerated without downloading raw survey files.

### Main paper (Tables 1–4, Figures 2–4)

```bash
python -m main_code.make_tables_figures
```

Outputs are written to `report/main/`. (Figure 1 is a schematic overview of the audit framework.)

### Supplementary material (Tables 1–2, 7–13, 15–19, 22–23, 25; Figures 1–3)

```bash
python -m supplement_code.make_tables_figures
```

Outputs are written to `report/supplement/`. To also generate the raw-data context tables (Supplementary Tables 3–6 and 14), supply the public microdata directories described below:

```bash
python -m supplement_code.make_tables_figures --acs-data data/acs --brfss-data data/brfss
```

---

## Data sources and use

We provide aggregate audit results and model selection scores in [`cell_outputs/`](cell_outputs/). To rerun the audits, download the public-use microdata directly from the agencies below.

- **ACS.** The U.S. Census Bureau provides the one-year American Community Survey Public Use Microdata Sample (PUMS). Download the [2021](https://www2.census.gov/programs-surveys/acs/data/pums/2021/1-Year/) and [2022](https://www2.census.gov/programs-surveys/acs/data/pums/2022/1-Year/) person files for CT, IN, MO, TN and WI.
- **BRFSS.** The Centers for Disease Control and Prevention (CDC) provides the combined Behavioral Risk Factor Surveillance System files for [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html) and [2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html) free of charge. Use the SAS Transport (XPT) files.
- **RECS.** Appendix E uses the U.S. Energy Information Administration's Residential Energy Consumption Survey CSV files for [2020](https://www.eia.gov/consumption/residential/data/2020/index.php?view=microdata) (January 2024 update) and [2024](https://www.eia.gov/consumption/residential/data/2024/index.php?view=microdata) (May 2026 release).

**Non-endorsement.** The analyses and conclusions are the authors' own. Use of CDC data and links to agency websites does not imply endorsement of the authors or this work by CDC, ATSDR, the U.S. Department of Health and Human Services, or the U.S. Government.

## Reproducing Audits from Public Survey Microdata

Place the extracted files under `data/`:

```text
data/
├── acs/
│   ├── 2021/psam_p09.csv   (and 18, 29, 47, 55)
│   └── 2022/psam_p09.csv   (and 18, 29, 47, 55)
├── brfss/
│   ├── LLCP2023.XPT
│   └── LLCP2024.XPT
└── recs/
    ├── recs2020_public.csv
    └── recs2024_public.csv
```

Run the main and supplementary audit pipelines from scratch:

```bash
# Main ACS and BRFSS audits
python -m main_code.run_main --output outputs
python -m main_code.make_tables_figures --cells outputs

# Supplementary audits (extensions, model selection, equalized-odds, RECS)
python -m supplement_code.run_supplement --output outputs
python -m supplement_code.make_tables_figures --cells outputs --acs-data data/acs --brfss-data data/brfss
```

See [`main_code/README.md`](main_code/README.md) and [`supplement_code/README.md`](supplement_code/README.md) for per-survey and per-analysis flags (`--survey`, `--analyses`).

---

## Finite-Population Simulation

The simulation study in Appendix D.7 (Supplementary Tables 20 and 21) runs 2,000 stratified cluster samples per setting and requires no external survey files:

```bash
python -m supplement_code.run_simulation --output-dir sim/normal1
python -m supplement_code.run_simulation --scope challenging --psu-multiplier 2 --output-dir sim/normal2
python -m supplement_code.run_simulation --scope challenging --psu-multiplier 4 --output-dir sim/normal4
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --output-dir sim/t1
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --psu-multiplier 2 --output-dir sim/t2
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --psu-multiplier 4 --output-dir sim/t4
```

Each command writes `coverage.csv` into its `--output-dir`.

---

## Citation

If you use this code or paper in your work, please cite:

```bibtex
@inproceedings{byun2027survey,
  title={From Survey Rows to Population Claims: Design-Aware Fairness Audits for Survey-Derived Benchmarks},
  author={Byun, Junyoung and Yu, Taeyoung},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), Special Track on AI for Social Impact},
  year={2027}
}
```

---

## License

The [MIT License](LICENSE) applies only to the research code in `main_code/` and `supplement_code/`. The original survey microdata remain subject to each agency's terms of use.
