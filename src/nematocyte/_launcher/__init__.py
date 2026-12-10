"""Launchers: each runs a batch of the jobs of a multirun, and returns their results."""

from .basic import launch_basic as launch_basic
from .processes import check_not_importing_main as check_not_importing_main
from .processes import launch_subprocess as launch_subprocess
from .slurm import launch_slurm as launch_slurm
from .slurm import slurm_parameters as slurm_parameters

__all__ = [
    "check_not_importing_main",
    "launch_basic",
    "launch_slurm",
    "launch_subprocess",
    "slurm_parameters",
]
