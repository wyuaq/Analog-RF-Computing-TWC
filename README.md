# Analog RF Computing

This repository contains the MATLAB simulation code to reproduce Figs. 4–10 of the following paper.

Wentao Yu and Vincent W.S. Wong, “[Analog RF computing: A new paradigm for energy-efficient edge AI over MU-MIMO systems](https://ieeexplore.ieee.org/document/11844153),” *IEEE Trans. Wireless Commun.*, early access, Dec. 14, 2026, doi: [10.1109/TWC.2026.3763334](https://doi.org/10.1109/TWC.2026.3763334).

If you find this code useful in your research, please cite our IEEE TWC paper and GLOBECOM workshop paper. The [BibTeX entries](#bibtex) for both papers are provided at the end of this README.

## Run Figs. 4–10

**Quick mode** uses fewer sweep points and trials to preview the trends in Figs. 4–10. **Paper mode** uses the full simulation settings and trial counts to reproduce the published results.

1. Open MATLAB with Deep Learning Toolbox. The simulations were tested in MATLAB R2025a with the SDPT3 solver in CVX.
2. Download and unzip [CVX](https://cvxr.com/cvx/download/). In MATLAB, set **Current Folder** to the extracted CVX folder and run `cvx_setup`.
3. Set **Current Folder** to the folder containing `run_experiments.m`. In the Command Window, run the command for your chosen mode.

| Mode | MATLAB command | Estimated runtime | Output folder |
| --- | --- | --- | --- |
| `quick` (default) | `run_experiments` | 10–20 min | `results/quick/` |
| `paper` | `run_experiments('all','paper')` | 1–2 hours | `results/paper/` |

The first argument defaults to `'all'` (Figs. 4–10). To run a single figure, pass its number. For example, `run_experiments(4)` previews Fig. 4 and `run_experiments(4,'paper')` uses the full settings.

We provide pretrained LeNet weights and the mixed-precision profiles for Fig. 6 in `data/models/`. If either is missing, the code automatically retrains LeNet or refits the profiles as needed.

## BibTeX

[Download both entries](references.bib)

```bibtex
@article{yu2026analogrf,
  author  = {Yu, Wentao and Wong, Vincent W. S.},
  title   = {Analog {RF} computing: A new paradigm for energy-efficient edge {AI} over {MU-MIMO} systems},
  journal = {IEEE Trans. Wireless Commun.},
  month   = dec,
  year    = {2026},
  doi     = {10.1109/TWC.2026.3763334},
  note    = {Early access, doi: 10.1109/TWC.2026.3763334}
}

@inproceedings{yu2026integrated,
  author    = {Yu, Wentao and Wong, Vincent W. S.},
  title     = {Analog {RF} computing for integrated data and {AI} flows over wireless networks},
  booktitle = {Proc. IEEE Global Commun. Conf. (GLOBECOM) Workshops},
  address   = {Macau S.A.R., China},
  month     = dec,
  year      = {2026}
}
```
