# Paper figures, version 2 (png only)

    uv run python -m experiments.paper_figures_v2.make_figures [name ...]      # config.yaml: models, colours, groups, countries, figures

Same conventions as `experiments/paper_figures` (per seed the mean over the countries first, bars = mean over seeds, thin line = +-1 sample std over seeds; single runs have none).
Colour = model family (yellow process-based, violet supervised ML, red deep learning, green TabICL, blue ours; lighter = second model of a family).

| figure | what |
|---|---|
| `rq1a` | NRMSE reduction (%) of every model relative to the average-yield baseline, one panel, models grouped: process-based, supervised ML, deep learning, tabular FMs |
| `rq1b` | spatial r, temporal r and anomaly r side by side (as they are, not relative), the same models plus average yield as the first row; spatial r has n = 16 countries (SE and SK have none for some models) |
| `rq2` | the ingredient ladder as a table (`rq2.md`, `rq2.tex`, `rq2.csv`): NRMSE, spatial r, temporal r, anomaly r, countries improved (vs default TabICL and vs the previous step) |
| `rq3a` | grouped permutation importance (delta NRMSE per feature group, CY-Bench, 7 countries) of the final model (3 seeds) next to default TabICL; results of `analysis/feature_importance/run_importance.py` for `final_seed{0,1,2}` |
| `rq3b` | sanity test: mean performance after pretraining with the yields shuffled within every table (final table, 3 seeds, `exp_13`) next to the SCM control and ours, relative to default TabICL. `rq3b_earlier_table` is the earlier 1-seed version on the dense EU grid + log-uniform table, with its real-yields twin |
| `rq4_regions`, `rq4_wheat` | generalisation as before (our model against default TabICL; US/SN/ZA maize and EU wheat), one bar per country and the mean |
