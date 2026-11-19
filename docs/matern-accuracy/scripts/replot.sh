#!/bin/bash
# Redraw the paper-style accuracy plots from every result so far, into ~/mx-runs/matern/plots and the repository docs folder.
cd ~/mx-runs/matern && ~/mx-runs/pyenv/bin/python plots4.py ~/mx-runs/matern/plots ~/hicma-x-mx/docs/matern-accuracy && ~/mx-runs/pyenv/bin/python plots_paper.py ~/mx-runs/matern/plots ~/hicma-x-mx/docs/matern-accuracy
