## Interpretation

- **Default TabICL is still the best on NRMSE outside EU maize.** On maize US, SN and ZA it scores 0.260, against 0.268-0.277
  for our priors. On EU wheat it scores 0.159, against 0.160-0.164. No continued-pretraining prior beats it on either task; WOFOST + noise
  comes closest (0.268 and 0.160). Every pretrained model has a higher spatial r than TabICL default (maize 0.870-0.885 vs 0.847,
  wheat 0.883-0.886 vs 0.862). What they lose is year-to-year skill.
- **SCM v3 vs WOFOST:** the NRMSE gap is small and partly within seed noise:
  - maize: +0.007 clean (2.5 se), +0.003 with noise (within noise);
  - wheat: +0.002 clean (2.0 se, borderline), +0.003 with noise (5.7 se).

  The clear difference is temporal skill. SCM v3 has a much lower temporal r on maize (0.36-0.39 vs 0.51) and on wheat
  (0.21-0.22 vs 0.31-0.32), and a lower anomaly r on wheat (0.16-0.17 vs 0.23). Spatial r is similar or slightly higher for SCM v3.
  This is the EU maize pattern (RESULTS_v3.md) made stronger: the v3 prior teaches differences between regions as well as WOFOST
  does, but the year-to-year weather response worse. Wheat is the strongest case, since the SCM is a maize model.
- **Yield noise:** the NRMSE change is within seed noise for both priors on both tasks (−0.001 to −0.007). On maize it raises
  anomaly r clearly for both priors: WOFOST 0.042 → 0.067 (10 se), SCM 0.050 → 0.069 (3.8 se). Anomaly r is close to zero for
  every model on that task, so this is a small gain from a very low level. On wheat, noise changes nothing beyond seed noise
  except a slightly lower spatial r (−0.002).
- **Within seed noise** (|diff| < 2 se):
  - noise vs clean NRMSE, both priors, both tasks;
  - SCM v3 vs WOFOST NRMSE with noise on maize;
  - SCM v3 vs WOFOST spatial r on wheat;
  - SCM v3 vs WOFOST anomaly r on maize.

  **Outside seed noise:**
  - SCM v3's lower temporal r on both tasks and lower anomaly r on wheat;
  - noise raising anomaly r on maize;
  - TabICL default's NRMSE lead.
- **Caveats:**
  - TabICL default is one deterministic run, so the se of the comparisons against it comes only from the other model's seeds.
    Large values (e.g. 30 se) overstate the certainty.
  - The new-regions task has only 3 countries, and Senegal dominates its NRMSE (0.47-0.49 vs 0.15-0.18 for US and ZA).
  - Temporal r of SCM v3 + noise on maize varies a lot between seeds (± 0.09).

