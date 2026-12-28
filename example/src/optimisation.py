"""Optimisation and training code."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import ImportString
from torch.nn import Parameter
from torch.optim import Optimizer

__all__ = ["OptimisationCfg"]


@dataclass(frozen=True)
class OptimisationCfg:
    """Config class for the optimisation."""

    lr: float = field(default=5.0e-5, doc="Learning rate.")
    weight_decay: float = field(default=0.0, doc="Weight decay.")
    # In a config file, this is an import path. nematocyte imports the class when it
    # builds the config, and reports an error if it is not an `Optimizer`. The default
    # has to be an import path as well, which a type checker does not expect here.
    optimizer_cls: ImportString[type[Optimizer]] = field(  # ty: ignore[invalid-assignment]
        default="torch.optim.AdamW",
        doc="Import path of the optimizer class.",
    )
    optimizer_kwargs: frozendict[str, Any] | None = field(
        default=None, doc="Further keyword arguments for the optimizer."
    )

    def build(self, params: Iterator[tuple[str, Parameter]]) -> Optimizer:
        # Instantiate the optimizer for the given parameters.
        raise NotImplementedError()
