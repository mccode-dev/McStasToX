# Custom NeXus API Reference

This page covers the public template-driven HDF5/NeXus writer. The
[conceptual guide](../user-guide/custom_nexus_concepts.md) explains how its
objects fit together; the [practical guide](../user-guide/custom_nexus.md)
contains examples and supported-HDF5 limits. Unless noted otherwise, import
the functions and classes below directly from `mcstastox`.

## Template Construction and Writing

```{eval-rst}
.. autofunction:: mcstastox.create_template

.. autofunction:: mcstastox.create_empty_template

.. autofunction:: mcstastox.write_nexus
```

`create_empty_template()` initializes the root `NX_class` attribute to `NXroot`;
it can be edited or removed through `template.attrs`. `create_template(...)`
retains the reference's root attributes and does not apply this default.

`write_nexus(template, output, *, source=None, entry_number=None,
read_chunk_size=100_000, write_chunk_size=100_000, overwrite=False,
validators=(), progress=None)` returns a `WriteReport`. `source` may be a full
path, an open `Read`/`Data`, a `SourceContext`, or `None` for static recipes.
An `entry_number` conflicting with a borrowed source is an error. `validators`
is a callable or iterable of callables receiving the completed, open temporary
`h5py.File`; raise an exception to prevent publication. `progress` receives a
`ProgressUpdate` before publication.

The writer opens path inputs read-only, rejects output/input aliases, and
publishes only after validation. It closes handles it owns and leaves borrowed
handles open. It requires explicit permission to replace an existing output.
Inputs must remain unchanged for the duration of inspection and writing.

## Template and Node Proxies

```{eval-rst}
.. autoclass:: mcstastox.NexusTemplate

.. automethod:: mcstastox.NexusTemplate.add_group
.. automethod:: mcstastox.NexusTemplate.add_dataset
.. automethod:: mcstastox.NexusTemplate.create_link
.. automethod:: mcstastox.NexusTemplate.move
.. automethod:: mcstastox.NexusTemplate.repair_links
.. automethod:: mcstastox.NexusTemplate.retained_datasets
.. automethod:: mcstastox.NexusTemplate.validate
.. automethod:: mcstastox.NexusTemplate.summary
```

`template[path]` returns a path-based `NodeProxy`; `del template[path]`
records removal. Add parent groups before children. `template.attrs` accesses
root attributes; `node.attrs` accesses a node's attributes. These are
instruction proxies, not live h5py groups, datasets, or attributes.

Both group creation methods require the keyword `nx_class`. Pass a NeXus class
name (for example, `nx_class="NXentry"`) to write the `NX_class` attribute, or
pass `nx_class=None` to create a plain HDF5 group without that attribute. You can
edit `NX_class` through `.attrs` afterward. The keyword does not change
inherited groups or check that the group's contents satisfy a NeXus definition.

### Dataset and Group Operations

`NodeProxy` is returned by template lookups and creation methods; it is not a
top-level import. Methods below return the proxy, allowing fluent calls.
Creation options such as `dtype`, `shape`, `maxshape`, physical `chunks`, and
compression settings are passed as keyword arguments where applicable.
Both `NexusTemplate.add_dataset` and `NodeProxy.add_dataset` accept an optional
`units` keyword that sets the new dataset's `units` attribute. It only labels
the data and does not convert values. Use `node.attrs["units"]` to edit units
later, including on inherited datasets.

```{eval-rst}
.. autoclass:: mcstastox.NexusTemplate.NodeProxy

.. automethod:: mcstastox.NexusTemplate.NodeProxy.add_group
.. automethod:: mcstastox.NexusTemplate.NodeProxy.add_dataset
.. automethod:: mcstastox.NexusTemplate.NodeProxy.describe
.. automethod:: mcstastox.NexusTemplate.NodeProxy.set_value
.. automethod:: mcstastox.NexusTemplate.NodeProxy.set_from
.. automethod:: mcstastox.NexusTemplate.NodeProxy.copy_from
.. automethod:: mcstastox.NexusTemplate.NodeProxy.set_from_result
```

| Operation | Inputs and semantics |
| --- | --- |
| `set_value(value, selection=None, ...)` | Record a literal whole replacement or destination selection update. |
| `set_from(callback, selection=None, ...)` | The callback receives a `SourceContext` and returns a scalar or small array. `selection` addresses the destination. |
| `copy_from(source, selection=None, *, read_chunk_size=None, write_chunk_size=None, columns=None, ...)` | `source` is a root-absolute source dataset path, `EventColumn`, `EventSource`, or `EventTransform`. `columns` is required for a source/transform event table and gives its ordered column names. |
| `set_from_result(source, selector, selection=None, ...)` | `selector` is a known `SourceResult` field name or a callback receiving a `SourceResult`. An unavailable `None` value needs a callback fallback. |

A whole binding clears previous dataset bindings; subsequent selection updates
are applied in recorded order. `copy_from` on an event stream requires a whole
destination binding, even for a full slice. For ordinary source-path copies,
`selection` is the destination selection and the whole source dataset must have
the selected shape. For a small source-side slice, use `set_from` with
`SourceContext.read(..., selection=...)`; it returns a materialized value.

### Attribute Operations

Attribute assignment `node.attrs[name] = value` records a literal. Access
`node.attrs[name]` for explicit bindings and `del node.attrs[name]` to remove
an attribute. Attributes do not support dataset selections or `copy_from`.

```{eval-rst}
.. autoclass:: mcstastox.NexusTemplate.AttributeProxy

.. automethod:: mcstastox.NexusTemplate.AttributeProxy.set_value
.. automethod:: mcstastox.NexusTemplate.AttributeProxy.set_from
.. automethod:: mcstastox.NexusTemplate.AttributeProxy.set_from_result
```

## McStas Source Access

```{eval-rst}
.. autoclass:: mcstastox.SourceContext
   :members: raw, mcstas, entry_name, entry, read, read_text, iter_dataset, close
```

`SourceContext(path, *, entry_number=None)` owns a path-backed source;
borrowing an open source never transfers ownership. `raw` is the file-wide
`h5py.File`; `mcstas` is the selected-entry McStas reader. `entry` provides
selected-entry-relative `read`, `read_text`, `iter_dataset`, and `raw` access.
File-wide `read` and `read_text` require absolute paths. Use `read` for raw
dtype-preserving values and `read_text` for explicitly decoded strings.

`read(path, selection=())` returns the selected value in memory. `()` selects
the whole dataset; integers remove an axis and slices retain one.
`iter_dataset(path, *, read_chunk_size=100_000, selection=())` iterates basic
positive-step selections along the first retained axis. Its chunk size is a row
count; trailing dimensions are not tiled by this method.

## Event Sources and Sampling

```{eval-rst}
.. autofunction:: mcstastox.event_source

.. autoclass:: mcstastox.EventSource
   :members: sample, preprocess, transform, schema, raw_schema, row_count, iter_chunks, output_variables, required_variables, execution_source, description

.. autoclass:: mcstastox.SamplingSettings

.. autofunction:: mcstastox.sample_event_chunks

.. autoclass:: mcstastox.SampledEventData
   :members: effective_duration, effective_duration_variance
```

`event_source(*, component_name=None, variables=("p", "t", "id"),
read_chunk_size=100_000, filter_zeros=False, weight_key="p")` records a lazy,
identity-based source. Explicit component names may be a string, list or
tuple. `None` selects components with pixel IDs in reader order. Variables are
exact McStas event names; requested components must all have compatible tables.

`source.sample(SamplingSettings(n_samples, seed=None, ordered=False,
weight_key="p"))` creates a new sampled source. The sampler uses weighted
sampling with replacement. `ordered=True` means input-stream order, not time
order. It adds the weight to raw dependencies even if it is not a projected
column. Sampling consumes input chunks but retains a sample-sized reservoir;
it is not bounded solely by `write_chunk_size`.

`source.preprocess(callback, *, schema, description=None)` returns a new
**unsampled** source. A callback receives an aligned dictionary of private,
read-only raw/stage input arrays and returns the complete dictionary declared
by `schema`. It may derive columns and reject rows, retaining order and original
weights. It must not expand, reorder or aggregate rows. The writer checks keys,
shape, length and casts, but the caller is responsible for correspondence,
unchanged retained weights, determinism and batch independence. Every stage
must retain the eventual sampling weight. Preprocessing an already sampled
source is an error.

`source.variables` contains raw requested names; `required_variables` also
contains hidden dependencies. `raw_schema(context)` inspects raw dependencies;
`schema(context)` returns the processed schema. `output_variables` lists names
available for projection. Both schema methods use metadata, not callbacks or
event payloads. `row_count(context)` returns `None` when filtering or
preprocessing makes the count unknown. `iter_chunks(context)` yields prepared
input dictionaries and does **not** perform sampling itself.

The following sampled result fields are available to `set_from_result`:
`n_written`, `n_selected`, `total_weight`, `total_weight_variance`,
`effective_duration`, and `effective_duration_variance`. For unsampled
sources, `n_written` is available but sampling statistics are `None`.
For a sampled source, `total_weight` and its variance are the accepted weight
sum and squared-weight sum. Duration is meaningful as exposure in seconds only
for count-rate weights; it is unavailable when the selected stream has no
positive weight.

## Event Transformations

```{eval-rst}
.. autoclass:: mcstastox.EventTransform
   :members: transform, apply, output_variables, execution_source, sampling, chunk_operations, description

.. autoclass:: mcstastox.EventColumn
   :members: scale, offset, convert_units, map_values, map, output_dtype, apply, execution_source, chunk_operations, target_unit, description

.. autoclass:: mcstastox.ChunkOperation
   :members: apply, description

.. autoclass:: mcstastox.ColumnOperation
```

`source.transform(callback, *, inputs, schema, description=None)` and
`transform.transform(...)` create row-preserving output stages after optional
sampling. `inputs` names the columns passed to the callback; `schema` declares
the entire output dictionary. No columns pass through implicitly. Stages can be
chained, projected with `transform[name]`, or bound as a table with `columns`.
All branches share the root source execution. Shared stage results are cached
for one output batch, then released. If a sampled weight is returned under its
weight name it must remain unit-valued.

`events[name]` and `transform[name]` return `EventColumn` projections. Their
operations execute in order. `map(callback, *, dtype, description=None)`
receives a private copy of one column and must preserve rows. `map_values`
uses exact keys and supports `missing="error"` or `"keep"`; integer output
rejects fractional values and overflow. `convert_units` supports the documented
small set of time and length conversions and does not modify unit attributes.

`ChunkOperation` is the immutable descriptor used by preprocessing and
multi-column transforms. Its `callback`, `inputs`, `schema` and `label` record
the declared operation; arbitrary callback behavior remains the caller's
responsibility.
`ColumnOperation` describes one step in an `EventColumn` pipeline.

## Diagnostics and Reports

```{eval-rst}
.. autoclass:: mcstastox.Diagnostic
.. autoclass:: mcstastox.ValidationReport
   :members: errors, warnings, raise_if_errors
.. autoclass:: mcstastox.RetainedDataset
.. autoclass:: mcstastox.SourceResult
.. autoclass:: mcstastox.DestinationResult
.. autoclass:: mcstastox.ProgressUpdate
.. autoclass:: mcstastox.WriteReport
```

| Record | Important fields |
| --- | --- |
| `ValidationReport` | `diagnostics`, `errors`, `warnings`; `raise_if_errors()` raises for errors. |
| `Diagnostic` | `severity`, `path`, `message`. Warnings are report diagnostics, not Python warning emissions. |
| `RetainedDataset` | `path`, `aliases`, `base_file`, `base_path`, `shape`, `dtype`, `logical_bytes`, `storage_bytes`, `partial`, `unknown_reason`. Sizes may be unknown; aliases are counted once. |
| `WriteReport` | `output`, `sources`, `destinations`, `diagnostics`, `retained_datasets`, `link_repairs`, `preprocessing`. Sources and preprocessing are keyed by root `EventSource`. |
| `SourceResult` | Shared execution counts, accepted-weight sums and effective duration fields described above. |
| `DestinationResult` | `shape`, `dtype`, `n_written`, root `source`, `transformations` descriptions and structured `chunk_operations`. |
| `ProgressUpdate` | `phase`, optional `path`, `rows`, optional `total`. Totals can be unknown. |

`template.summary()` and `template.validate()` do not run callbacks or sample
events. In the current implementation passing `source=` does not inspect
provider schemas there; writer preflight checks them. Inspect the report and
validate domain-specific metadata and NeXus conventions with the intended
consumer before treating a file as instrument-equivalent.
