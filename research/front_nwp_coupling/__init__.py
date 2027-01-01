"""
Specialista R2 (T04): Aggancio Front Dynamics Tracker <-> Campi 2D NWP.
Modulo isolato in research/front_nwp_coupling/ (non modifica src/ né cloud_run_v61/).
"""
from .config import COUPLING_PARAMS, NWP_MODELS
from .nwp_grid import fetch_nwp_2d_window, remap_nwp_to_common_grid
from .coupling_engine import run_front_nwp_coupling

__all__ = [
    "COUPLING_PARAMS",
    "NWP_MODELS",
    "fetch_nwp_2d_window",
    "remap_nwp_to_common_grid",
    "run_front_nwp_coupling",
]
