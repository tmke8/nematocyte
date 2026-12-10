"""Launchers that run the jobs of a multirun in processes of their own."""

from .processes import check_not_importing_main as check_not_importing_main
from .processes import launch_subprocess as launch_subprocess

__all__ = ["check_not_importing_main", "launch_subprocess"]
