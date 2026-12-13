# Supplementary analyses

Run the commands from the directory containing `main_code/` and `supplement_code/` with Python 3.11.

```bash
python -m pip install -r supplement_code/requirements.txt
```

### Tables and figures from the audit cells

To use the included audit cells, run

```bash
python -m supplement_code.make_tables_figures
```

The script writes numerical results for Tables 1–2, 7–13, 15–19, 22–23 and 25, and the three supplementary figures to `report/supplement/`. To include sample sizes, prevalence, accuracy and design information for Tables 3–6 and 14, supply the public data described in `main_code/README.md`.

```bash
python -m supplement_code.make_tables_figures --acs-data data/acs --brfss-data data/brfss
```

### Run supplementary audits from survey records

For Section E, download the [Residential Energy Consumption Survey](https://www.eia.gov/consumption/residential/) public microdata for 2020 and 2024. Save the CSV files as `data/recs/recs2020_public.csv` and `data/recs/recs2024_public.csv`. After running the main audits, use the same output directory.

```bash
python -m supplement_code.run_supplement --output outputs
python -m supplement_code.make_tables_figures --cells outputs --acs-data data/acs --brfss-data data/brfss
```

Use `--analyses` with one or more of `acs_extensions`, `brfss_extensions`, `selection`, `equalized_odds` and `recs` for individual analyses. Run the two survey extensions together to produce combined files.

For Table 23, the minimax rule uses validation scores from the earlier year. We split ACS households and BRFSS sampling units within each state. We evaluate the selected models in the following year. Table 24 uses the same Washington validation split and a fixed random seed for both postprocessors. To generate its six gaps and accuracies in `outputs/equalized_odds_summary.csv` using BRFSS alone, run

```bash
python -m supplement_code.run_supplement --analyses equalized_odds
```

### Finite-population simulation

The simulation uses 2,000 samples per setting and requires no survey files. Each command writes `coverage.csv` to the specified directory. The baseline gives Table 20 and the first row of Table 21. The remaining commands give the other rows of Table 21.

```bash
python -m supplement_code.run_simulation --output-dir sim/normal1
python -m supplement_code.run_simulation --scope challenging --psu-multiplier 2 --output-dir sim/normal2
python -m supplement_code.run_simulation --scope challenging --psu-multiplier 4 --output-dir sim/normal4
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --output-dir sim/t1
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --psu-multiplier 2 --output-dir sim/t2
python -m supplement_code.run_simulation --scope challenging --critical-reference design-t --psu-multiplier 4 --output-dir sim/t4
```
