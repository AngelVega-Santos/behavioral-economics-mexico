# Behavioral economics and financial decisions in Mexico
**Author:** Angel Vega-Santos

Empirical study based on Mexico's National Financial Inclusion Survey (ENIF) 2024. Phase 1 audits person-level microdata and reproduces the official saving categories among adults aged 18–70; it also reports descriptive estimates for all adults (18+).

## Reproduce
1. Download the original ENIF CSV ZIP from [INEGI](https://www.inegi.org.mx/programas/enif/2024/).
2. Place the unchanged ZIP at `data/raw/enif_2024_bd_csv.zip`. The source data are not redistributed here.
3. Create a virtual environment, then run `pip install -r requirements.txt`.
4. Run `jupyter notebook notebooks/01_data_audit.ipynb`.
5. Execute all cells; aggregate tables and a figure are written to `reports/tables/` and `figures/`.

The original notebook cells have been run against the supplied ZIP. The four official saving category estimates match to one decimal. No causal inference or complex-survey standard errors are claimed yet. See [Spanish summary](README_ES.md).

## Phase 2: analytic data and survey-weighted models
Run `python src/analysis.py` or execute `notebooks/02_base_analitica_y_modelos.ipynb`. It generates a local person-level analytical CSV (excluded from Git), aggregate tables and figures. The main model adjusts for sex, age, age squared, education, activity, insufficient income, locality and region. Logit variance uses stratified ultimate-cluster Taylor linearization; domain exclusions have zero influence while all sampled PSU pairs are retained. Eight model specifications include sensitivity analyses. Run `python -m unittest discover -s tests -v` for checks. The reported estimates are associations, not causal effects. Composite indices have low/moderate internal consistency; use direct-item sensitivity results as corroboration.

## Phase 3: behavioral profiles, prediction and dashboard (v1.0.0)
After auditing and running the econometric pipeline, execute:
```bash
python src/machine_learning.py
python dashboard/generate.py
python -m unittest discover -s tests -v
```
Open `docs/index.html` in a browser (standalone; no external libraries or data download required). For GitHub Pages select **Settings → Pages → Deploy from a branch → main → /docs**. The HTML contains aggregated results only. The training data and row-level analytical CSV must stay outside the public repository.

Weighted K-means evaluates 2–6 clusters with three behavioral indicators (not saving); the selected solution has two exploratory profiles. Grouped 80/20 PSU split and 4-fold grouped cross-validation compare prevalence-only reference, socioeconomic/logit-integrated, Random Forest and histogram gradient boosting models. Random Forest was selected strictly by training CV AUC, although integrated logit is nearly as predictive in held-out testing. Feature importance uses weighted held-out permutation (not SHAP), with 20 repeats.

All outputs are cross-sectional associations; prediction is not prospective. There are no uncertainty intervals for ML performance. The econometric survey variance implementation has internal tests but has not been independently benchmarked against specialized survey software. The standalone dashboard's JavaScript was tested with a simulated DOM; a full browser visual test could not run in the execution environment. See `reports/informe_resultados.md` for findings in Spanish.
