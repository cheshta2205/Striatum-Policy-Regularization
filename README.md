# Policy regularization and the striatal division of labor: simulation code

Code for Bhatia, Gershman & Lai, "Policy regularization as a unifying theory of the striatal division of labor in learning." MATLAB R2021a. Run each script from its own folder.

| Folder / file | Contents | Figures |
|---|---|---|
| `1_main_simulations/` | The four paradigms (`sim_yin_devaluation`, `sim_castane_reversal`, `sim_turner_sequencing`, `sim_kevin_sequencing`). Modes: `'main'`, `'sweep'` (robustness), `'main_vanilla'` (vanilla RL), `'dlstau'` (partial DLS, Turner only) | 2–5, S1, S2 |
| `2_daw_dual_controller/` | Dual-controller model of Daw, Niv & Dayan (2005); `position_unknown/` and `position_known/` | S3–S6 |
| `3_fixed_beta/` | Our model with β fixed at 1, 3, 10 (`run_fixed_beta`) | S7 |
| `4_turner_partial_dls/` | Plots partial DLS lesions (`plot_turner_dls_tau`) | S8 |
| `make_model_comparisons.m` | Side-by-side comparison figures | S2–S7 |
