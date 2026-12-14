"""Redraw only Fig. 2 (fig_psev) from the saved CV predictions: python plot_psev.py"""
from cv_scores import CV, figure, load_cv
figure({v: load_cv(CV[v], "test") for v in ("C", "A") if load_cv(CV[v], "test") is not None})
