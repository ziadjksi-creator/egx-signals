"""Variant of lab_lgbm_live.py: only the LightGBM setup with the next-day tree sizes for 5 sessions and the month."""
import os
import runpy

os.environ.update(LAB_WHICH="new63")
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_lgbm_live.py"), run_name="__main__")
