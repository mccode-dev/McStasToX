# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Mccode-dev contributors (https://github.com/mccode-dev)
# ruff: noqa: E402, F401, I

import importlib.metadata

try:
    __version__ = importlib.metadata.version(__package__ or __name__)
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

del importlib

from ._event_source import (
    ChunkOperation,
    ColumnOperation,
    EventColumn,
    EventSource,
    EventTransform,
    SourceContext,
    event_source,
)
from ._recipe import (
    AttributeProxy,
    Diagnostic,
    NexusRecipe,
    NodeProxy,
    RetainedDataset,
    ValidationReport,
    create_empty_recipe,
    create_recipe,
)
from ._writer import (
    DestinationResult,
    ProgressUpdate,
    ProviderMapping,
    SourceResult,
    WriteReport,
    write_nexus,
)
from .LoadFile import Data as Read
from .LoadFile import Transfer
from .Sampling import (
    PoissonSampling,
    ReservoirSampling,
    SampledEventData,
    sample_event_chunks,
)


def __getattr__(name: str):
    # Deprecated names that still work, with a warning. Remove in a later release.
    if name == "SamplingSettings":
        import warnings

        warnings.warn(
            "mcstastox.SamplingSettings is deprecated and will be removed in a "
            "later release; use mcstastox.ReservoirSampling, which takes the "
            "same arguments",
            FutureWarning,
            stacklevel=2,
        )
        return ReservoirSampling
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
