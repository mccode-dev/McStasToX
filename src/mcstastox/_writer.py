# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 McCode-dev contributors (https://github.com/mccode-dev)
"""Execute a NeXus layout recipe without changing either input file.

Ordinary HDF5 transfers are tiled. Event input uses the existing row iterator,
and sampled input uses the existing collecting sampler once per source identity.
Only writer-side transformations and projections are output-batched; this does
not remove the sampler's O(n_samples * variables) memory requirement.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import h5py
import numpy as np

from ._event_source import (
    ChunkOperation,
    EventColumn,
    EventSource,
    EventTransform,
    SourceContext,
    _checked_cast,
)
from ._recipe import (
    Binding,
    Diagnostic,
    NexusRecipe,
    NodePlan,
    RetainedDataset,
    _dtype_has,
    _has_references,
    _literal_spec,
    _selection,
)
from .ReadNeXus import _validate_chunk_size
from .Sampling import PoissonSampling, PoissonThinner, sample_event_chunks


@dataclass(frozen=True)
class SourceResult:
    """Statistics for one event-source execution during a write.

    Every destination bound to the same source shares one record. Bind these
    values into the output with :meth:`NodeProxy.set_from_result`.

    Attributes
    ----------
    n_written:
        Number of event rows written for this source.
    n_selected:
        Number of sampled events; ``None`` without sampling.
    total_weight:
        Sum of the accepted (post-preprocessing) weights seen by the sampler;
        ``None`` without sampling.
    total_weight_variance:
        Sum of the squared accepted weights; ``None`` without sampling.
    effective_duration:
        The measuring time, in seconds, that the sample represents when the
        weights are count rates in 1/s. For :class:`PoissonSampling` this is
        its ``measurement_time``. For :class:`ReservoirSampling` it is
        ``n_selected / total_weight``, and ``None`` when no weight is
        positive. ``None`` without sampling.
    effective_duration_variance:
        Variance of ``effective_duration``: ``0`` for
        :class:`PoissonSampling`, propagated from ``total_weight_variance``
        for :class:`ReservoirSampling`, ``None`` when the duration is ``None``.
    """

    n_written: int
    n_selected: int | None = None
    total_weight: float | None = None
    total_weight_variance: float | None = None
    effective_duration: float | None = None
    effective_duration_variance: float | None = None


@dataclass(frozen=True)
class DestinationResult:
    """What was written to one event-backed output dataset.

    Attributes
    ----------
    shape, dtype:
        Shape and dtype of the written dataset.
    n_written:
        Number of rows written.
    source:
        Root :class:`EventSource` that supplied the rows.
    transformations:
        Human-readable descriptions of the column operations applied.
    chunk_operations:
        The :class:`ChunkOperation` transforms applied after sampling, in order.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    n_written: int
    source: EventSource | str | None = None
    transformations: tuple[str, ...] = ()
    chunk_operations: tuple[ChunkOperation, ...] = ()


@dataclass(frozen=True)
class ProgressUpdate:
    """A coarse progress message passed to the ``progress`` callback.

    Attributes
    ----------
    phase:
        Stage of the write: ``"preflight"``, ``"copy"``, ``"sample"``,
        ``"write"``, ``"validate"`` or ``"finalize"``.
    path:
        Output dataset being written, when the phase concerns one dataset.
    rows:
        Rows written so far in this phase. Updates are coarse and are not
        percentages; ``0`` means the count is not yet known.
    """

    phase: str
    path: str | None = None
    rows: int = 0


def _root_source(provider: Any) -> Any:
    """Return the root EventSource behind a source, transform or column."""
    return getattr(provider, "execution_source", provider)


class ProviderMapping(Mapping[Any, Any]):
    """Read-only mapping from an event source to its per-write record.

    Keys are root :class:`EventSource` objects, but lookups also accept any
    :class:`EventTransform` or :class:`EventColumn` derived from that source,
    so ``report.sources[events["id"]]`` finds the record for ``events``.
    """

    def __init__(self, data: Mapping[EventSource, Any] = ()) -> None:
        self._data = dict(data)

    def __getitem__(self, provider: Any) -> Any:
        return self._data[_root_source(provider)]

    def __contains__(self, provider: object) -> bool:
        return _root_source(provider) in self._data

    def __iter__(self) -> Iterator[EventSource]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"ProviderMapping({len(self._data)} sources)"


@dataclass(frozen=True, repr=False)
class WriteReport:
    """Summary of a completed :func:`write_nexus` call.

    Attributes
    ----------
    output:
        Absolute path of the published file.
    sources:
        One :class:`SourceResult` per executed event source. Look up with the
        source, or with any transform or column derived from it.
    destinations:
        One :class:`DestinationResult` per output dataset written from events,
        keyed by output path (hard-link aliases share one record).
    diagnostics:
        Warnings and notes collected from validation and writing.
    retained_datasets:
        Datasets copied unchanged from the template file, as from
        :meth:`NexusRecipe.retained_datasets`.
    link_repairs:
        ``(old_path, new_path)`` pairs repaired by :meth:`NexusRecipe.move`
        or :meth:`NexusRecipe.repair_links`.
    preprocessing:
        The preprocessing stages applied to each source, in order.
    """

    output: Path
    sources: ProviderMapping = field(default_factory=ProviderMapping)
    destinations: Mapping[str, DestinationResult] = field(
        default_factory=lambda: MappingProxyType({})
    )
    diagnostics: tuple[Diagnostic, ...] = ()
    retained_datasets: tuple[RetainedDataset, ...] = ()
    link_repairs: tuple[tuple[str, str], ...] = ()
    preprocessing: ProviderMapping = field(default_factory=ProviderMapping)

    def __repr__(self) -> str:
        return (
            f"WriteReport(output={str(self.output)!r}, sources={len(self.sources)}, "
            f"datasets={len(self.destinations)}, diagnostics={len(self.diagnostics)})"
        )


def _tiles(shape: tuple[int, ...], limit: int) -> Iterator[tuple[slice, ...]]:
    """Bound ordinary-copy slabs by elements, including very wide single rows."""
    if not shape:
        yield ()
        return
    if 0 in shape:
        return
    tile = [1] * len(shape)
    remaining = limit
    for axis in reversed(range(len(shape))):
        tile[axis] = min(shape[axis], remaining)
        remaining = max(1, remaining // tile[axis])
    start = [0] * len(shape)
    while True:
        yield tuple(
            slice(offset, min(offset + step, size))
            for offset, size, step in zip(start, shape, tile, strict=True)
        )
        for axis in reversed(range(len(shape))):
            start[axis] += tile[axis]
            if start[axis] < shape[axis]:
                break
            start[axis] = 0
        else:
            return


def _supported_dtype(dtype: np.dtype) -> None:
    if dtype.subdtype is not None:
        raise TypeError("Top-level HDF5 array datatypes are not supported")
    if _dtype_has(dtype, lambda d: h5py.check_dtype(ref=d) is not None):
        raise TypeError("Object/region reference datasets are not supported")
    if _dtype_has(
        dtype, lambda d: d.kind == "O" and h5py.check_string_dtype(d) is None
    ):
        raise TypeError("Non-string variable-length/object datasets are not supported")
    if _dtype_has(dtype, lambda d: d.kind in "mMU"):
        raise TypeError(f"Unsupported HDF5 dtype {dtype}")


def _cast_value(value: Any, dtype: np.dtype, *, explicit: bool) -> np.ndarray:
    if value is None:
        raise ValueError("Binding value is unavailable (None); supply a fallback")
    if isinstance(value, (h5py.Dataset, h5py.Group)):
        raise TypeError("Callbacks must return values, not live HDF5 objects")
    if _has_references(value):
        raise TypeError("Reference-bearing values are not supported")
    dtype = np.dtype(dtype)
    _supported_dtype(dtype)
    array = np.asarray(value)
    string = h5py.check_string_dtype(dtype)
    if string is not None:
        encoded = []
        for item in array.flat:
            if not isinstance(item, (str, bytes, np.str_, np.bytes_)):
                raise TypeError("String destinations require text or bytes")
            raw = item.encode(string.encoding) if isinstance(item, str) else bytes(item)
            if string.length is not None and len(raw) > string.length:
                raise ValueError(
                    "Value would truncate a fixed-length string; use a whole "
                    "replacement with a wider dtype"
                )
            if string.length is None and b"\0" in raw:
                raise ValueError("Variable-length strings cannot contain NUL")
            encoded.append(raw)
        if string.length is not None:
            return np.asarray(encoded, dtype=dtype).reshape(array.shape)
        return np.asarray(encoded, dtype=object).reshape(array.shape)
    if dtype.kind in "iufc":
        if (
            not explicit
            and dtype.kind in "fc"
            and not np.can_cast(array.dtype, dtype, casting="safe")
        ):
            raise ValueError(
                f"Unsafe implicit cast from {array.dtype} to {dtype}; specify dtype"
            )
        return _checked_cast(
            array.astype(np.uint8) if array.dtype.kind == "b" else array, dtype
        )
    if dtype.kind == "b":
        if array.dtype.kind not in "biuf" or not np.all((array == 0) | (array == 1)):
            raise ValueError("Boolean destinations require boolean or 0/1 values")
    elif not np.can_cast(array.dtype, dtype, casting="safe"):
        raise ValueError(f"Unsafe cast from {array.dtype} to {dtype}")
    return array.astype(dtype, copy=False)


def _output_dtype(
    plan: NodePlan, incoming: np.dtype, explicit_keys: set[str], *, whole: bool
) -> np.dtype:
    dtype = np.dtype(plan.creation.get("dtype", incoming))
    # A whole, implicit text replacement may grow rather than silently truncate.
    if whole and "dtype" not in explicit_keys:
        old, new = h5py.check_string_dtype(dtype), h5py.check_string_dtype(incoming)
        if old is not None and new is not None:
            if old.encoding == "utf-8":
                length = (
                    None
                    if old.length is None or new.length is None
                    else max(old.length, new.length)
                )
                dtype = np.dtype(h5py.string_dtype("utf-8", length=length))
            elif new.length is None or (
                old.length is not None and new.length > old.length
            ):
                dtype = incoming
    _supported_dtype(dtype)
    return dtype


@contextmanager
def _destination_error(path: str, source: Any = None) -> Iterator[None]:
    try:
        yield
    except (ValueError, TypeError, OverflowError, KeyError, OSError) as error:
        origin = (
            source if isinstance(source, str) else getattr(source, "description", "")
        )
        message = f"Destination {path}"
        if origin:
            message += f" from {origin}"
        raise type(error)(f"{message}: {error}") from error


def _selected_shape(shape: tuple[int, ...], selection: Any) -> tuple[int, ...]:
    return shape if selection is None else _selection(shape, selection)[0]


def _assign(
    dataset: h5py.Dataset, value: Any, selection: Any, *, explicit: bool
) -> None:
    cast = _cast_value(value, dataset.dtype, explicit=explicit)
    wanted = _selected_shape(dataset.shape, selection)
    if selection is None:
        if cast.shape != wanted:
            raise ValueError(f"Value shape {cast.shape} differs from dataset {wanted}")
    elif np.broadcast_shapes(cast.shape, wanted) != wanted:
        raise ValueError(f"Value shape {cast.shape} cannot broadcast to {wanted}")
    dataset[() if selection is None else selection] = cast


def _target_slice(
    destination: h5py.Dataset, selection: Any, slab: tuple[slice, ...]
) -> tuple:
    if selection is None:
        return slab
    _, regions = _selection(destination.shape, selection)
    items = selection if isinstance(selection, tuple) else (selection,)
    missing = destination.ndim - sum(item is not Ellipsis for item in items)
    expanded = []
    for item in items:
        expanded.extend([slice(None)] * missing if item is Ellipsis else [item])
    expanded.extend([slice(None)] * (destination.ndim - len(expanded)))
    target, axis = [], 0
    for item, region in zip(expanded, regions, strict=True):
        if isinstance(item, (int, np.integer)):
            target.append(region.start)
        else:
            part = slab[axis]
            target.append(
                slice(
                    region.start + part.start * region.step,
                    region.start + part.stop * region.step,
                    region.step,
                )
            )
            axis += 1
    return tuple(target)


def _copy_dataset(
    source: h5py.Dataset,
    destination: h5py.Dataset,
    read_size: int,
    write_size: int,
    *,
    selection: Any = None,
    explicit: bool = False,
) -> None:
    if source.shape != _selected_shape(destination.shape, selection):
        raise ValueError(
            f"Source {source.name} shape {source.shape} "
            "differs from destination selection"
        )
    for slab in _tiles(source.shape, read_size):
        block = source[slab]
        block = _cast_value(block, destination.dtype, explicit=explicit)
        for part in _tiles(block.shape, write_size):
            absolute = tuple(
                slice(outer.start + inner.start, outer.start + inner.stop)
                for outer, inner in zip(slab, part, strict=True)
            )
            destination[_target_slice(destination, selection, absolute)] = block[part]


def _same_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and os.path.samefile(left, right)


@dataclass
class _SourceChecks:
    schemas: dict[EventSource, dict[str, np.dtype]] = field(default_factory=dict)
    consumers: dict[EventSource, list[NodePlan]] = field(default_factory=dict)
    event_keys: set[Any] = field(default_factory=set)
    preprocessing: dict[EventSource, tuple[ChunkOperation, ...]] = field(
        default_factory=dict
    )


def _check_sources(
    plans: Iterable[NodePlan],
    context: SourceContext,
    output: Path | None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> _SourceChecks:
    """Check every source binding against the McStas file, reading metadata only.

    Without ``on_error`` the first problem is raised. With it, each problem is
    reported as ``on_error(path, error)`` and checking continues.
    """
    checks = _SourceChecks()
    schemas, consumers = checks.schemas, checks.consumers

    def inspect_dataset(dataset: h5py.Dataset) -> None:
        if output is not None and _same_file(output, Path(dataset.file.filename)):
            raise ValueError("Output path aliases a resolved source input file")
        if dataset.shape is None:
            raise TypeError("Null source datasets are unsupported")
        if dataset.is_virtual or dataset.external:
            raise TypeError(
                "Source virtual datasets and external raw storage are unsupported"
            )
        _supported_dtype(dataset.dtype)

    def register(provider: Any) -> EventSource:
        provider = _root_source(provider)
        if not isinstance(provider, EventSource):
            raise TypeError(
                "Result bindings require an EventSource, EventTransform or EventColumn"
            )
        if provider not in schemas:
            reader, components, schema, _ = provider._inspect(context)
            for component in components:
                inspect_dataset(reader.get_info_entry(component)["events"])
            schemas[provider] = provider._processed_schema(schema)
            consumers[provider] = []
            checks.preprocessing[provider] = provider.preprocessors
        return provider

    def check(plan: NodePlan, binding: Binding) -> None:
        if binding.kind == "result":
            register(binding.value[0])
        elif binding.kind == "copy":
            value = binding.value
            if isinstance(value, (EventSource, EventTransform, EventColumn)):
                if binding.selection is not None:
                    raise ValueError("Event projections require whole-dataset bindings")
                provider = register(value.execution_source)
                projection = value.source if isinstance(value, EventColumn) else value
                projected_schema = projection._processed_schema(schemas[provider])
                if isinstance(value, EventColumn):
                    value.output_dtype(projected_schema[value.variable])
                else:
                    columns = binding.options.get("columns")
                    if not columns or len(set(columns)) != len(columns):
                        raise ValueError("Event tables need unique columns")
                    for column in columns:
                        if column not in projection.output_variables:
                            raise ValueError(f"Undeclared table column {column}")
                consumers[provider].append(plan)
                checks.event_keys.add(plan.object_key)
            elif isinstance(value, str):
                inspect_dataset(context._dataset(value))
            else:
                raise TypeError("Unsupported copy provider")

    def guarded(plan: NodePlan, binding: Binding) -> None:
        try:
            with _destination_error(plan.path, binding.value):
                check(plan, binding)
        except (ValueError, TypeError, OverflowError, KeyError, OSError) as error:
            if on_error is None:
                raise
            on_error(plan.path, error)

    for plan in plans:
        if (
            output is not None
            and plan.kind == "external"
            and _same_file(output, Path(plan.link.filename))
        ):
            raise ValueError("Output path aliases a retained external input file")
        for binding in (*plan.bindings, *plan.attributes.values()):
            guarded(plan, binding)
    return checks


def _source_diagnostics(
    recipe: NexusRecipe, source: Any, entry_number: int | None
) -> list[Diagnostic]:
    """Report problems with the recipe's McStas bindings as error diagnostics."""
    diagnostics: list[Diagnostic] = []
    try:
        with SourceContext(source, entry_number=entry_number) as context:
            unique: dict[Any, NodePlan] = {}
            for plan in recipe._snapshot().values():
                unique.setdefault(plan.object_key, plan)

            def collect(path: str, error: Exception) -> None:
                message = str(error).removeprefix(f"Destination {path}").lstrip(": ")
                diagnostics.append(Diagnostic("error", path, message))

            _check_sources(unique.values(), context, None, collect)
    except (OSError, KeyError, TypeError, ValueError) as error:
        diagnostics.append(
            Diagnostic("error", "/", f"Cannot check the McStas file: {error}")
        )
    return diagnostics


def write_nexus(
    recipe: NexusRecipe,
    output: str | os.PathLike[str],
    *,
    source: Any = None,
    entry_number: int | None = None,
    read_chunk_size: int = 100_000,
    write_chunk_size: int = 100_000,
    overwrite: bool = False,
    validators: Any = (),
    progress: Callable[[ProgressUpdate], None] | None = None,
) -> WriteReport:
    """Write a NeXus file from a recipe.

    The file is written to a temporary file next to ``output`` and only
    renamed to ``output`` when everything, including ``validators``,
    has succeeded. On failure an existing ``output`` is left untouched.
    The template file and the McStas file are only read.

    Parameters
    ----------
    recipe:
        The recipe to execute.
    output:
        Path of the file to write. Its directory must exist.
    source:
        The McStas file: a path, an open ``mcstastox.Read`` object, or a
        :class:`SourceContext`. Not needed if the recipe has no bindings
        to McStas data. A path is opened and closed by the writer; an
        open object is left open.
    entry_number:
        Which entry of a scan file to read, starting at 1. Defaults to
        1 for a path; an open object keeps its own entry.
    read_chunk_size, write_chunk_size:
        Batch sizes for reading and writing: rows for events, elements
        for other copies. They limit memory for streamed copies, but not
        for sampling, which keeps the whole sample in memory.
    overwrite:
        Allow replacing an existing ``output``.
    validators:
        A function or list of functions called with the finished
        ``h5py.File`` before it is published. Raise an exception to
        reject the file.
    progress:
        Called with a :class:`ProgressUpdate` at each stage.

    Returns
    -------
    :
        What was written, including event-source statistics and
        diagnostics.

    Raises
    ------
    FileExistsError
        If ``output`` exists and ``overwrite`` is false.
    ValueError
        If the recipe has validation errors, or ``output`` is one of the
        input files.
    """
    if not isinstance(recipe, NexusRecipe):
        raise TypeError("recipe must be a NexusRecipe")
    _validate_chunk_size(read_chunk_size, allow_none=False)
    _validate_chunk_size(write_chunk_size, allow_none=False)
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None")
    validators = (validators,) if callable(validators) else tuple(validators)
    if any(not callable(validator) for validator in validators):
        raise TypeError("validators must contain callables")
    output = Path(output).expanduser().absolute()
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output.parent}")
    if output.is_dir():
        raise IsADirectoryError(str(output))
    if os.path.lexists(output) and not overwrite:
        raise FileExistsError(str(output))

    def notify(phase: str, path: str | None = None, rows: int = 0) -> None:
        if progress is not None:
            progress(ProgressUpdate(phase, path, rows))

    temporary: Path | None = None
    with ExitStack() as inputs:
        context = inputs.enter_context(SourceContext(source, entry_number=entry_number))
        input_paths = [recipe.template_path] if recipe.template_path is not None else []
        if context._data is not None:
            input_paths.append(Path(context.raw.filename))
        if any(_same_file(output, path) for path in input_paths):
            raise ValueError("Output path aliases a source or template input file")
        base = (
            inputs.enter_context(h5py.File(recipe.template_path, "r"))
            if recipe.template_path is not None
            else None
        )
        notify("preflight")
        validation = recipe.validate()
        validation.raise_if_errors()
        snapshot = recipe._snapshot()
        diagnostics = list(validation.diagnostics)
        retained = tuple(recipe.retained_datasets())
        sources: dict[EventSource, SourceResult] = {}
        destinations: dict[str, DestinationResult] = {}
        preprocessing: dict[EventSource, tuple[ChunkOperation, ...]] = {}
        unique: dict[Any, NodePlan] = {}
        aliases: dict[Any, list[str]] = {}
        for path, plan in snapshot.items():
            unique.setdefault(plan.object_key, plan)
            aliases.setdefault(plan.object_key, []).append(path)
        checks = _check_sources(unique.values(), context, output)
        schemas, consumers, event_keys = (
            checks.schemas,
            checks.consumers,
            checks.event_keys,
        )
        preprocessing.update(checks.preprocessing)

        def full_binding(plan: NodePlan) -> Binding | None:
            return next((b for b in plan.bindings if b.selection is None), None)

        fd, name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        os.close(fd)
        temporary = Path(name)
        published = False
        try:
            with h5py.File(temporary, "w") as destination:
                created: dict[Any, h5py.Group | h5py.Dataset] = {
                    snapshot["/"].object_key: destination
                }

                def attach(
                    plan: NodePlan, obj: Any, paths: tuple[str, ...] | None = None
                ) -> None:
                    for path in aliases[plan.object_key] if paths is None else paths:
                        if path == "/":
                            continue
                        if path in destination:
                            if destination[path].id != obj.id:
                                raise ValueError(f"Conflicting output alias {path}")
                        else:
                            destination[path] = obj

                for plan in snapshot.values():
                    if plan.kind == "group" and plan.path != "/":
                        if plan.object_key not in created:
                            created[plan.object_key] = destination.create_group(
                                plan.path
                            )
                        # Parent groups must exist before their aliases are attached.
                        attach(plan, created[plan.object_key], (plan.path,))

                def explicit_keys(plan: NodePlan) -> set[str]:
                    return recipe._objects[plan.object_key].explicit_creation

                def create(
                    plan: NodePlan, shape: tuple, dtype: np.dtype, *, grow: bool = False
                ) -> h5py.Dataset:
                    spec = dict(plan.creation)
                    spec.update(shape=shape, dtype=dtype)
                    if grow and "maxshape" not in spec:
                        spec["maxshape"] = (None, *shape[1:])
                    with _destination_error(plan.path):
                        obj = destination.create_dataset(plan.path, **spec)
                        created[plan.object_key] = obj
                        attach(plan, obj)
                    return obj

                def record(plan: NodePlan, origin: Any = None) -> None:
                    obj = created[plan.object_key]
                    provider = (
                        origin.execution_source
                        if isinstance(
                            origin, (EventSource, EventTransform, EventColumn)
                        )
                        else origin
                    )
                    chunk_operations = getattr(origin, "chunk_operations", ())
                    operations = (
                        tuple(op.description for op in origin.operations)
                        if isinstance(origin, EventColumn)
                        else ()
                    )
                    result = DestinationResult(
                        obj.shape,
                        obj.dtype,
                        obj.shape[0] if obj.shape else 1,
                        provider,
                        (
                            *tuple(op.description for op in chunk_operations),
                            *operations,
                        ),
                        chunk_operations,
                    )
                    for path in aliases[plan.object_key]:
                        destinations[path] = result

                def resolve(binding: Binding) -> Any:
                    if binding.kind == "literal":
                        return binding.value
                    if binding.kind == "callback":
                        return binding.value(context)
                    if binding.kind == "result":
                        provider, selector = binding.value
                        result = sources[_root_source(provider)]
                        value = (
                            getattr(result, selector)
                            if isinstance(selector, str)
                            else selector(result)
                        )
                        if value is None:
                            raise ValueError(
                                f"Result {selector!r} is unavailable (None); "
                                "supply a fallback callback"
                            )
                        return value
                    raise TypeError("This binding is not a small value")

                def apply_update(plan: NodePlan, binding: Binding) -> None:
                    obj = created[plan.object_key]
                    with _destination_error(plan.path, binding.value):
                        if binding.kind == "copy":
                            _copy_dataset(
                                context._dataset(binding.value),
                                obj,
                                binding.options.get("read_chunk_size", read_chunk_size),
                                binding.options.get(
                                    "write_chunk_size", write_chunk_size
                                ),
                                selection=binding.selection,
                                explicit="dtype" in explicit_keys(plan),
                            )
                        else:
                            _assign(
                                obj,
                                resolve(binding),
                                binding.selection,
                                explicit="dtype" in explicit_keys(plan),
                            )

                def ordinary(plan: NodePlan) -> None:
                    binding = full_binding(plan)
                    with _destination_error(
                        plan.path, binding.value if binding else None
                    ):
                        value = None
                        original = None
                        if binding is not None and binding.kind == "copy":
                            original = context._dataset(binding.value)
                            shape, incoming = original.shape, original.dtype
                        elif binding is not None:
                            value = resolve(binding)
                            if value is None:
                                raise ValueError("Binding value is unavailable (None)")
                            shape, incoming = _literal_spec(value)
                        elif plan.base_path is not None:
                            original = base[plan.base_path]
                            shape, incoming = original.shape, original.dtype
                        else:
                            shape = plan.creation["shape"]
                            incoming = plan.creation["dtype"]
                        dtype = _output_dtype(
                            plan,
                            np.dtype(incoming),
                            explicit_keys(plan),
                            whole=binding is not None,
                        )
                        obj = create(plan, shape, dtype)
                        if original is not None:
                            options = binding.options if binding is not None else {}
                            _copy_dataset(
                                original,
                                obj,
                                options.get("read_chunk_size", read_chunk_size),
                                options.get("write_chunk_size", write_chunk_size),
                                explicit="dtype" in explicit_keys(plan),
                            )
                        elif binding is not None:
                            _assign(
                                obj,
                                value,
                                None,
                                explicit="dtype" in explicit_keys(plan),
                            )
                        record(
                            plan,
                            binding.value
                            if binding and binding.kind == "copy"
                            else None,
                        )
                        notify("copy", plan.path, obj.shape[0] if obj.shape else 1)

                for plan in unique.values():
                    if plan.kind != "dataset" or plan.object_key in event_keys:
                        continue
                    binding = full_binding(plan)
                    if binding is None or binding.kind != "result":
                        ordinary(plan)

                def execute_provider(
                    provider: EventSource, plans: list[NodePlan]
                ) -> None:
                    # A local execution scope releases every payload view before the
                    # next independent collecting sampler is called.
                    schema = dict(schemas[provider])
                    sampled = None
                    thinner = None
                    if isinstance(provider.sampling, PoissonSampling):
                        # Poisson thinning decides each event on its own, so the
                        # thinned chunks stream like unsampled input.
                        thinner = PoissonThinner(provider.sampling)
                        schema[provider.sampling.weight_key] = np.dtype("float64")
                        count = None
                        batches = (
                            thinner.thin(chunk)
                            for chunk in provider.iter_chunks(context)
                        )
                    elif provider.sampling is not None:
                        notify("sample", rows=0)
                        sampled = sample_event_chunks(
                            provider.iter_chunks(context), provider.sampling
                        )
                        count = len(next(iter(sampled.values()))) if sampled else 0
                        sources[provider] = SourceResult(
                            count,
                            count,
                            sampled.total_weight,
                            sampled.total_weight_variance,
                            sampled.effective_duration,
                            sampled.effective_duration_variance,
                        )
                        schema[provider.sampling.weight_key] = np.dtype("float64")
                        batches = (sampled,) if count else ()
                    else:
                        count = provider.row_count(context)
                        batches = provider.iter_chunks(context)
                    batch_size = min(
                        [write_chunk_size]
                        + [
                            full_binding(plan).options.get(
                                "write_chunk_size", write_chunk_size
                            )
                            for plan in plans
                        ]
                    )
                    for plan in plans:
                        binding = full_binding(plan)
                        column = binding.value
                        projection = (
                            column.source if isinstance(column, EventColumn) else column
                        )
                        projected_schema = (
                            projection._processed_schema(schema)
                            if isinstance(projection, EventTransform)
                            else schema
                        )
                        if isinstance(column, EventColumn):
                            incoming = column.output_dtype(
                                projected_schema[column.variable]
                            )
                            trailing = ()
                        else:
                            names = binding.options["columns"]
                            incoming = np.result_type(
                                *(projected_schema[name] for name in names)
                            )
                            trailing = (len(names),)
                        dtype = _output_dtype(
                            plan, incoming, explicit_keys(plan), whole=True
                        )
                        create(
                            plan,
                            (0 if count is None else count, *trailing),
                            dtype,
                            grow=count is None,
                        )
                    offset = 0
                    for chunk in batches:
                        length = len(next(iter(chunk.values())))
                        for start in range(0, length, batch_size):
                            stop = min(start + batch_size, length)
                            batch = {
                                key: values[start:stop] for key, values in chunk.items()
                            }
                            transformed = {}
                            for plan in plans:
                                binding = full_binding(plan)
                                obj = created[plan.object_key]
                                with _destination_error(plan.path, binding.value):
                                    if count is None:
                                        obj.resize(offset + stop - start, axis=0)
                                    if isinstance(binding.value, EventColumn):
                                        values = binding.value.apply(
                                            batch, cache=transformed
                                        )
                                    else:
                                        table_batch = (
                                            binding.value.apply(
                                                batch, cache=transformed
                                            )
                                            if isinstance(binding.value, EventTransform)
                                            else batch
                                        )
                                        # Preserve mixed integer IDs before stacking.
                                        values = np.column_stack(
                                            [
                                                _cast_value(
                                                    table_batch[name],
                                                    obj.dtype,
                                                    explicit="dtype"
                                                    in explicit_keys(plan),
                                                )
                                                for name in binding.options["columns"]
                                            ]
                                        )
                                    _assign(
                                        obj,
                                        values,
                                        slice(offset, offset + stop - start),
                                        explicit="dtype" in explicit_keys(plan),
                                    )
                            offset += stop - start
                            notify("write", rows=offset)
                    if count is not None and offset != count:
                        raise ValueError(
                            "Event source row count changed during writing"
                        )
                    if thinner is not None:
                        settings = provider.sampling
                        sources[provider] = SourceResult(
                            offset,
                            offset,
                            thinner.total_weight,
                            thinner.total_weight_variance,
                            float(settings.measurement_time),
                            0.0,
                        )
                    elif provider.sampling is None:
                        sources[provider] = SourceResult(offset)
                    for plan in plans:
                        record(plan, full_binding(plan).value)

                for provider, plans in consumers.items():
                    execute_provider(provider, plans)

                for plan in unique.values():
                    if plan.kind == "dataset":
                        binding = full_binding(plan)
                        if binding is not None and binding.kind == "result":
                            ordinary(plan)
                        for update in plan.bindings:
                            if update.selection is not None:
                                apply_update(plan, update)
                    if plan.kind not in {"group", "dataset"}:
                        continue
                    obj = created[plan.object_key]
                    for name, binding in plan.attributes.items():
                        with _destination_error(plan.path + "@" + name):
                            value = resolve(binding)
                            _, dtype = _literal_spec(value)
                            cast = _cast_value(value, dtype, explicit=True)
                            obj.attrs.create(name, cast, dtype=dtype)
                for plan in snapshot.values():
                    if plan.kind in {"soft", "external"} and not destination.get(
                        plan.path, getlink=True
                    ):
                        destination[plan.path] = plan.link
                notify("validate")
                for validator in validators:
                    validator(destination)
                destination.flush()
            # Reopen after HDF5 has closed so its final writes are included.
            # A writable descriptor is required by fsync on some platforms.
            with open(temporary, "r+b") as completed:
                os.fsync(completed.fileno())
            notify("finalize")
            if overwrite:
                os.replace(temporary, output)
            else:
                # Unlike rename on POSIX, link fails atomically if output appeared.
                os.link(temporary, output)
            published = True
        finally:
            failure = sys.exc_info()[1]
            try:
                temporary.unlink(missing_ok=True)
            except OSError as error:
                message = f"Temporary file cleanup failed for {temporary}: {error}"
                if published:
                    diagnostics.append(Diagnostic("warning", str(temporary), message))
                elif failure is not None:
                    if hasattr(failure, "add_note"):
                        failure.add_note(message)
                else:
                    raise
        return WriteReport(
            output=output,
            sources=ProviderMapping(sources),
            destinations=MappingProxyType(destinations),
            diagnostics=tuple(diagnostics),
            retained_datasets=retained,
            link_repairs=tuple(recipe._repairs),
            preprocessing=ProviderMapping(preprocessing),
        )
