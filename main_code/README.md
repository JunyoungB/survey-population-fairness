# From Survey Rows to Population Claims
## Design-Aware Fairness Audits for Survey-Derived Benchmarks

Run the commands below from the directory containing `main_code/`. Use Python 3.11 and the pinned dependencies. In particular, the random forests use scikit-learn 1.7.2.

```bash
python -m pip install -r main_code/requirements.txt
```

### Main tables and figures

To use the included audit cells, run

```bash
python -m main_code.make_tables_figures
```

This writes the numbers for Tables 1–4 and the plots for Figures 2–4 to `report/main/`. Figure 1 illustrates the audit framework.

### Run the audits from public survey records

Download the one-year ACS person files for CT, IN, MO, TN and WI from the Census Bureau ([2021](https://www2.census.gov/programs-surveys/acs/data/pums/2021/1-Year/), [2022](https://www2.census.gov/programs-surveys/acs/data/pums/2022/1-Year/)). Download the combined BRFSS XPT files from the CDC ([2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html)). Extract the files into this layout.

```text
data/acs/2021/psam_p09.csv   (also 18, 29, 47, 55)
data/acs/2022/psam_p09.csv   (also 18, 29, 47, 55)
data/brfss/LLCP2023.XPT
data/brfss/LLCP2024.XPT
```

```bash
python -m main_code.run_main --output outputs
python -m main_code.make_tables_figures --cells outputs
```

Use `--survey acs` or `--survey brfss` to fit models for one survey. The table and figure script uses both surveys. Supplementary analyses reuse the audit functions in this directory.
