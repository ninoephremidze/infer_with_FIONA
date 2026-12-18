# Carr et al. 2026 PBH constraint tables (not committed)

`paper/paper2/pbh_probes_population.py` draws the literature bounds on f_PBH from the digitized tables of Carr et al.
2026 (arXiv:2601.06024), distributed by Ville Vaskonen at https://github.com/vianvask/PBHconstraints under the MIT
license. Paper II used commit ef2fb03aa0f6c3fab58e9b23ee64331e88c75a86. The repository head has moved on since, so the
fetch script pins that commit.

```bash
bash data/external_bounds/fetch_pbhconstraints.sh     # -> data/external_bounds/PBHconstraints/
```

The script keeps the 26 `.dat` tables (log10 M/Msun, log10 f_PBH), `LICENSE` and `README.md`, and drops the 11 MB
Mathematica notebook. It checks the tables against the copy used for the paper. The directory is not committed. Add
this line to the top-level `.gitignore`:

```
data/external_bounds/PBHconstraints/
```

`scripts/10_pbh_population/pbh_pop_exact.py` reads the same tables for its printed comparison and its `lit` array.
Set `PBHCONSTRAINTS_DIR` to use another location.
