"""Variant of lab_lgbm.py: LightGBM with extremely randomised splits (extra_trees), a common guard against overfitting."""
import os
import runpy

os.environ.update(LAB_NAME="lgbm_c", LAB_KINDS="lgbm", LAB_LGBM_EXTRA='{"extra_trees": true}')
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_lgbm.py"), run_name="__main__")
