"""Variant of lab_lgbm.py: LightGBM with row bagging (80% of rows per tree)."""
import os
import runpy

os.environ.update(LAB_NAME="lgbm_b", LAB_KINDS="lgbm", LAB_LGBM_EXTRA='{"subsample": 0.8, "subsample_freq": 1}')
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_lgbm.py"), run_name="__main__")
