# Code for *Beyond Stellar Rank: Control Parameters for Scalable Optical Non-Gaussian State Generation*

This repository provides tools and examples for optimizing non-Gaussian quantum state generation using control parameters, along with scripts to reproduce key figures from the associated work.

---

## ⚙️ Requirements

- Python ≥ 3.x  
- [MrMustard](https://github.com/XanaduAI/MrMustard) == 0.7.3  
- MATLAB 

---

## 📁 Repository Structure

### Optimization
* `cparam_optimizer.py`
  Optimization class for non-Gaussian state generators using control parameters.

* `cparam_util.py`
  Utility functions for optimization and analysis.

* `cparam_optimizer.ipynb`
  Demonstrates optimization for:

  * Cat states
  * CPS states
  * GKP states
  * Random states

  → Reproduces **Fig. 7**

### Cat state squeezing

* `matlab/calc_cat_squeezing.m`
  Computes ( x^2 ) squeezing
* `plot_cat_squeezing.ipynb`
  Visualization
  → **Fig. 2 (b), (c)**

### CPS non-Gaussian squeezing

* `matlab/calc_cps_squeezing.m`
  Computes cubic non-Gaussian squeezing
* `plot_cps_squeezing.ipynb`
  Visualization
  → **Fig. 2 (e), (f)**

### GKP nonlinear squeezing
* `plot_gkp_squeezing.ipynb`
  GKP nonlinear squeezing calculation and visualization
  → **Fig. 13**


* `plot_cpara_cd.ipynb`
  Eigenvalues of control matrix ( C ) vs ( s_0 )
  → **Fig. 4**


## 📖 Citation

If you use this code, please cite the associated paper.

---

## 📬 Contact

For questions or issues, please contact the author.