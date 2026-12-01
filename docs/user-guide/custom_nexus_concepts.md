# Custom NeXus: Concepts

McStas simulations and instrument data-reduction software do not necessarily
describe detectors, events, or metadata in the same way. The custom NeXus
writer lets you place simulation data in a layout chosen for the software that
will read it.

## NeXus and your target reader

[NeXus](https://manual.nexusformat.org/) is a standard for organizing scientific
data used by neutron scattering instruments, commonly stored in HDF5 files.
It defines classes such as `NXentry` and `NXevent_data`, as well as application
definitions for particular experiments. McStas writes its own layout;
McStasToX lets you map the simulation data into a different layout.
It does not mean every instrument uses the same paths, geometry, metadata or
event conventions. Start by finding out what your target analysis software and
instrument or facility require; a file that is valid HDF5 is not automatically
suitable for that reader.

An HDF5 file is a tree: **groups** contain groups and **datasets**, datasets
hold values, and **attributes** describe groups or datasets. Paths such as
`/entry/events/event_id` locate nodes in that tree. This is the same vocabulary
used by [h5py](https://docs.h5py.org/en/stable/quick.html), which can also open
the finished file. A NeXus group carries an `NX_class` attribute to identify its
class; its name and its class are different things.

In the quick start, `/entry` is the group name and `NXentry` is its class.
The `events` group has class `NXevent_data` and contains the `event_id` dataset:

```text
/
└── entry             group, NX_class = NXentry
    └── events        group, NX_class = NXevent_data
        └── event_id  dataset (other event fields omitted here)
```

## Build a recipe

A **template** records a recipe for the output tree. Start with
`create_empty_template()` to build it from scratch, or
`create_template(reference_path)` to retain and edit the layout and content of
an existing **reference** file. The optional McStas **source** is the file
providing simulation data; it need not be the same file as the reference.
Retained reference data and metadata are copied, not automatically made
appropriate for a simulation.

An empty template starts with root `NX_class="NXroot"`; you can edit or remove
that attribute. A reference-based template retains its reference root attributes
instead, without adding this default.

Add groups with the required keyword `nx_class`, for example
`template.add_group("/entry", nx_class="NXentry")`. Use `nx_class=None`
for an ordinary HDF5 group with no NeXus class. Add datasets beneath the
groups, then give them literal values or **bindings**: instructions to obtain
values from the source at write time. Either dataset creation method accepts
optional `units="..."` to label a new dataset; it does not convert its values.
Existing or inherited datasets can have their units edited through `.attrs`.
For example, `copy_from(...)` binds a
dataset to source data. `write_nexus(...)` executes the recipe into a separate
output file; it does not modify the source or reference.

Continue with [Quick Start: Write a NeXus Event File](custom_nexus_quickstart.md),
which builds a small tree and opens it with h5py. Then see
[Custom NeXus Files](custom_nexus.md) for real source bindings and the
[API reference](../api-reference/custom_nexus.md) for signatures.

## Further details

The following sections cover the writing process and advanced scientific
and operational considerations. They are useful when adapting the quick start
to an instrument, but are not required to run it.

## The Three Inputs

```text
Reference NeXus file   ── retained layout, metadata and data ──┐
                                                               ├─> new NeXus file
McStas NeXus file      ── event and other source data ─────────┤
                                                               │
Template instructions  ── edits, bindings and transformations ─┘
```

The **reference** supplies the initial output structure and retained content.
It can be an instrument skeleton or an experimental file. An empty template
needs no reference. A reference may contain old measurements and metadata;
retention means copying them, not asserting they are valid for a simulation.

The **McStas source** supplies events and arbitrary source datasets. Normalized
event access uses one selected McStas entry. Explicit absolute HDF5 paths can
read other entries. The output layout does not have to use the same entry or
component names as either input.

The **template** is a reusable set of instructions. Editing it does not change
the reference or read whole event datasets. A write combines the instructions
with the reference and source to create a separate output file. A recipe may
also write static values without a McStas source.

## From Recipe to Published File

1. Choose `create_template(reference_path)` or `create_empty_template()`.
2. Inspect the layout and decide which reference content to retain, replace,
   move or remove. A retained-data audit identifies large and unknown-size
   inherited datasets; it cannot decide whether any metadata is scientifically
   appropriate.
3. Add literal values, source calculations, source dataset copies and event
   bindings. Set units and other attributes deliberately.
4. Inspect `summary()` and `validate()`. They describe instructions and
   diagnostics without executing callbacks or sampling. Source schema checks
   occur in writer preflight, not simply because `source=` was passed to
   `validate()`.
5. Call `write_nexus()` with the recipe, output path and, if required, a
   McStas source. The writer checks inputs, writes to a temporary file, resolves
   result-dependent fields, runs optional validators, and publishes the output.
   On failure before publication, an existing output is left untouched.
6. Inspect the returned report and open the file with the intended consumer.

The reference and source must be complete and remain unchanged while being
inspected and written. Passing a source path gives the writer an owned handle;
an already open `Read` or `SourceContext` is borrowed and remains caller-owned.
Output paths cannot alias an input. Overwriting an existing output requires
`overwrite=True`.

## A Binding Is an Instruction, Not a Value

Dataset and attribute operations describe where their values will come from:

| Instruction | Meaning | When it is evaluated |
| --- | --- | --- |
| `set_value(value)` | Use a literal. | Recorded in the template. |
| `set_from(callback)` | Calculate a small value using a `SourceContext`. | During writing. |
| `copy_from(source)` | Transfer an absolute source dataset path or an event projection. | During writing. |
| `set_from_result(events, selector)` | Use statistics from one event-source execution. | After that execution. |

The same distinction applies to attributes, except that attributes do not
have a streaming `copy_from` operation. A callback is opaque to the writer:
its name and user description are recorded for inspection, but the writer
cannot verify what the callback means scientifically.

Whole-dataset bindings replace a destination's payload. Selection updates
modify a region of the destination and retain its other values. For ordinary
`copy_from` paths, `selection` is a **destination** selection; the whole
source dataset must fit that selection. Direct event-stream `copy_from`
bindings currently require the whole destination. For a small source slice,
use `set_from(lambda source: source.read(path, selection=...))`; the returned
value is materialized in memory. Destination selections can be used with that
callback independently of the source selection.

## One Event Stream, One Shared Sample

An `event_source` describes which McStas components and variables to read.
It is a specification, not a stored event array. The writer groups all
destinations using the **same source object** into one execution. If the
source is sampled, those destinations receive the same sampled rows and stay
aligned, even when they are in different output groups.

```text
raw event chunks -> optional zero filter -> optional preprocess -> optional sample
                                                                    |
                     output batches -> transforms -> event_id       |
                                  └---------------> time offset     |
                                  └---------------> extra columns   |
                                                                    └-> statistics
```

Creating two sampled-source objects creates two independent executions, even
if their settings and seeds match. Reusing a template starts a new execution on
each write. A fixed seed reproduces the current sampler for the same inputs,
component order, settings, filtering, preprocessing and input partitioning.
Changing only the output write batch size does not change the selection.

With no explicit component name, event access selects components with pixel
IDs. A logger without pixel IDs must be selected explicitly. The reader checks
the required variables for every selected component. The sampling weight may
be a hidden input even if it is not an output column.

### Preprocessing and Output Transformations

Use `.preprocess(...)` for instrument-specific acceptance or derived variables
needed **before sampling**. For example, a callback can calculate voxel IDs
from absorption-logger positions, reject hits outside the detector and return
the retained original weights. Its declared schema describes the complete
output of that stage. The writer applies the stages to each input chunk before
the sampler sees it. Existing `filter_zeros=True` acts on the raw stream first.

Use `.transform(...)` or column operations for calculations **after optional
sampling**. A transform operates on declared variables and must preserve event
row count and order. Reusing the same transform shares its calculation within
each output batch. Neither operation creates separate detector streams or
performs a global sort.

Callbacks must preserve alignment and be deterministic and independent of
batch boundaries. The writer validates schemas, dimensions, row counts and
casts, but cannot prove that a returned ID, time and weight describe the same
event or that a retained weight is unchanged. Instrument code owns those
scientific decisions. See the [preprocessing example](custom_nexus.md#preprocess-before-sampling)
for the callback contract.

## What Sampling Statistics Mean

The existing sampler performs weighted reservoir sampling **with replacement**.
For positive input weight it produces the requested number of unit-weight
events; an input event may be selected more than once. The sampler accumulates
the sum of accepted weights `W` and their squared-weight sum `W2`. If input
weights represent rates, a sample of `n` events has effective duration `n / W`.
The reported duration variance propagates `W2`. Arbitrary weights do not
automatically define a physical exposure in seconds.

Preprocessing rejection changes `W` and `W2` to describe the accepted stream.
Do not renormalize surviving weights to the original total unless an explicit
scientific model calls for a different operation. A zero/empty accepted stream
has no effective duration; a result binding must supply a fallback or fail.
Simulation duration, sample effective exposure, and a synthetic pulse-clock
span are distinct quantities and should not be silently interchanged.

## Time, IDs and NeXus Semantics

The writer moves and transforms values as instructed; it does not infer an
instrument's pixel numbering, geometry, pulse origin, event grouping, or
acquisition epoch. `ordered=True` requests sampled events in **input order**,
not time order. A time-unit conversion or modulo operation alone does not
construct `event_time_zero` or `event_index`, nor identify the pulse that
emitted a neutron.

Changing a `units` attribute does not change values, and converting values does
not automatically update the attribute. Likewise, inherited metadata may refer
to the reference run rather than the simulation. Check event indexes, pulse
conventions, geometry, units, sample information, run identity and exposure
against the requirements of the target instrument and consumer. A caller
validator can reject an output before publication; loading and checking a
representative file in the intended analysis software remains important.

## Data Size and Memory

Ordinary retained/source dataset copying uses tiled transfers. Unsampled event
processing reads and writes in batches, provided user callbacks also operate
within each batch. Consequently, the input and output files can be larger than
RAM. Physical HDF5 storage chunks are independent of application batch sizes.

The current sampler reads input in chunks but retains an `n_samples`-sized
reservoir for each prepared column, including hidden weights. Result copies,
optional input-order sorting, input blocks and callback temporaries add memory.
A very large input can therefore be sampled, but the requested sample must fit
in available memory with those overheads. Output batching does not bound the
sampler. No production-file peak-memory benchmark or sample-size-independent
sampler is currently provided.

Event read and write batch sizes count **rows**; ordinary copy batches count
**elements**, not bytes. The reader currently loads a row block across the full
event-table width before selecting requested variables. Smaller read batches
reduce that block's size, but the settings are not a total-memory limit and do
not bound user-supplied lookup tables or callback allocations.

## Current Scope

The core supports explicit, chunk-oriented preparation and custom layouts; it
does not provide built-in instrument geometry, global event sorting, synthetic
pulse/index generation, detector-stream routing, histogram-to-event generation,
or multi-file event pooling. These require instrument code or future adapters.
Not all HDF5 features can be retained safely; consult the
[Review, Links and Publication](custom_nexus.md#review-links-and-publication)
for the supported boundary and failure behavior.
