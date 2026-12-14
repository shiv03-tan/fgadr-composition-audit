"""Redraw Fig. 4 (fig_psev) with Arial, like the other figures. CPU, a few seconds.
Run from C:\\Users\\d1121\\cloen:   python plot_psev_mlj.py
Writes the figure to the same place as before (see the 'saved' line in cv_scores.py: fig_psev.pdf / .png)."""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
from cv_scores import CV, figure, load_cv

data = {v: load_cv(CV[v], "test") for v in ("C", "A")}
data = {v: d for v, d in data.items() if d is not None}
figure(data)
print("redrawn fig_psev.pdf with Arial")
