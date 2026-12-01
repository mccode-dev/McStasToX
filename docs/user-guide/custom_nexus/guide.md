# Guide

This guide is organized by task. Each section explains when you need it and
shows a short example. Read [Concepts](concepts.md) first if the
terms *template file* and *recipe* are new, and try the
[quick start](quickstart.md) to see a complete script.

All examples use `import mcstastox as mx`.

## Start a recipe from a template file

Reduction software for an instrument reads files in that instrument's layout.
The easiest way to match it is to start from a file the software already reads:
the **template file**. This can be a measured data file or an empty skeleton
file from the facility.

{func}`mx.create_recipe(template_path) <mcstastox.create_recipe>` gives you a recipe that contains the template
file's complete structure, metadata and data. You then adapt it in two ways:

- **edit it directly**: change metadata, remove old data and add new groups or
  datasets;
- **map McStas data into it**: fill datasets with McStas events or other
  simulated values when the file is written.

```python
import mcstastox as mx

recipe = mx.create_recipe("instrument-template.nxs")
recipe["/entry/title"].set_value("Simulated run")
```

Everything you don't change is copied from the template file into the output.
Creating and editing the recipe doesn't modify the template file, and very
little of it is read until you inspect or write the recipe.

Without a template file, start from {func}`mx.create_empty_recipe() <mcstastox.create_empty_recipe>` and build every
group yourself, as in the [quick start](quickstart.md).

## Get an overview of the template file

A measured template file often holds data that doesn't belong in a simulated
file. Old event data is the usual example, and it can be large. Before mapping
McStas data in, find out what the template file contains and decide what to
keep.

{meth}`recipe.retained_datasets() <mcstastox.NexusRecipe.retained_datasets>` lists every dataset that will be copied unchanged,
with its size. Use `min_bytes` to show only the large ones:

```python
recipe = mx.create_recipe("measured-run.nxs")
for dataset in recipe.retained_datasets(min_bytes=100 * 1024**2):
    print(dataset.path, dataset.shape, dataset.logical_bytes)
```

Remove what you don't need, the same way you remove a key from a dictionary:

```python
del recipe["/entry/old_events"]
```

The same object can appear under several paths. NeXus files use hard links for
this: McStas, for example, puts each detector's event group under both
`/entry1/instrument/...` and `/entry1/data/...`. Removing one path keeps the
data reachable through the others. List them with {meth}`aliases <mcstastox.NexusRecipe.aliases>`:

```python
print(recipe.aliases("/entry1/data/detector_events"))
```

{meth}`recipe.summary() <mcstastox.NexusRecipe.summary>` prints the whole recipe: each node, where its content comes
from, and your edits.

## Edit metadata

Metadata such as the title, sample name or start time usually has to describe
the simulation instead of the template's measurement.

`recipe[path]` returns the group or dataset at `path` as a {class}`NodeProxy <mcstastox.NodeProxy>`. Set dataset values with
{meth}`set_value <mcstastox.NodeProxy.set_value>` and attributes with {class}`attrs <mcstastox.AttributeProxy>`:

```python
recipe["/entry/title"].set_value("Simulated run")
recipe["/entry/sample/name"].set_value("Vanadium (simulated)")
recipe["/entry/instrument"].attrs["comment"] = "Written from McStas"
```

Add groups and datasets with {meth}`add_group <mcstastox.NexusRecipe.add_group>` and {meth}`add_dataset <mcstastox.NexusRecipe.add_dataset>`. Groups need an
explicit NeXus class, or `nx_class=None` for a plain HDF5 group:

```python
sim = recipe.add_group("/entry/simulation", nx_class="NXcollection")
sim.add_dataset("program", "McStas 3.5")
sim.add_dataset("wavelength", 1.8, units="angstrom")
```

`units=` only sets the `units` attribute; the values are not converted.

A class name that is not a NeXus base class, such as a misspelled
`"NXentyr"`, gives a warning straight away, with a suggestion such as
"did you mean 'NXentry'?". It is still allowed, for facilities that use their
own classes.

### Choosing a dtype

Declare the output type when you add the dataset, and leave out the shape. The
shape comes from the data you bind later:

```python
recipe.add_dataset("/entry/events/event_id", dtype="int32")
```

The rule is:

1. A `dtype=` given to a binding method such as `copy_from(..., dtype=...)` wins.
2. Otherwise the `dtype=` from `add_dataset` is used.
3. Otherwise the dataset keeps the type of the value or source data. A dataset
   inherited from the template file keeps its template type when you copy data
   into it.

Values are cast with checks: an integer that doesn't fit, or a fractional value
written to an integer dataset, is an error instead of being silently changed.

## Read McStas events

McStas writes detector events as weighted rays: each event has variables such
as the pixel `id`, the time `t` and a weight `p`. {func}`mx.event_source <mcstastox.event_source>` describes
which events to read. It doesn't open any file:

```python
events = mx.event_source(component_name="detector", variables=("id", "t"))
```

- `component_name` is the McStas component that recorded the events. Pass a list
  to read several components one after the other. With no name, every
  component that records pixel IDs is read.
- `variables` are the McStas variable names, used exactly as McStas stores them.

`events["id"]` and `events["t"]` are **columns**. Bind a column to an output
dataset with {meth}`copy_from <mcstastox.NodeProxy.copy_from>`:

```python
recipe["/entry/events/event_id"].copy_from(events["id"])
```

The McStas file is given when writing:
{func}`mx.write_nexus(recipe, "simulated.nxs", source="mccode.h5") <mcstastox.write_nexus>`.

## The event pipeline

McStas events rarely go into a file unchanged. Real instruments record
unit-weight events, so the weighted McStas rays are usually **sampled**. Pixel
IDs may need to be renumbered, and times converted to other units or corrected.
Some instruments also need events dropped or pixels assigned from positions
*before* sampling. The event pipeline is where all of this happens.

One event source can feed several output datasets. For example, a McStas
detector records both the time `t` and the pixel `id` of each event; after
sampling, the times go to `event_time_offset` and the IDs to `event_id`. The
stages up to sampling run once and are shared; after that, each output has its
own optional conversions.

```{graphviz}
:alt: Event pipeline. Shared stages, run once per event source: McStas events, then optional filter zeros, optional preprocess and optional sample, with optional statistics such as the duration when sampling was performed. The stream then splits into independent outputs: column t through an optional transform into a required output dataset, and column id through an optional transform into further optional output datasets.
:align: center

digraph pipeline {
    rankdir=LR;
    compound=true;
    node [fillcolor=white];

    subgraph cluster_shared {
        label="Shared: runs once per event source";
        style="rounded,filled"; fillcolor="#eef3f8"; color="#8aa0b6";
        events [label="McStas events\n(id, t, p, ...)", style="rounded,filled"];
        filter [label="Filter zeros\n(optional)", style="rounded,dashed,filled"];
        pre [label="Preprocess\n(optional)", style="rounded,dashed,filled"];
        sample [label="Sample\n(optional)", style="rounded,dashed,filled"];
        statistics [label="Statistics, e.g. duration\n(optional, only if\nsampling was performed)", style="rounded,dashed,filled"];
        events -> filter -> pre -> sample;
        sample -> statistics [style=dashed];
        { rank=same; sample; statistics; }
    }

    subgraph cluster_outputs {
        label="Per output: each one independent";
        style="rounded,filled"; fillcolor="#f6f3ea"; color="#b6a68a";
        t_transform [label="Transform t\n(optional)", style="rounded,dashed,filled"];
        t_output [label="Output dataset\ne.g. event_time_offset", style="rounded,filled"];
        id_transform [label="Transform id\n(optional)", style="rounded,dashed,filled"];
        id_output [label="More output datasets\n(optional)\ne.g. event_id", style="rounded,dashed,filled"];
        t_transform -> t_output;
        id_transform -> id_output;
    }

    sample -> t_transform [label="column t"];
    sample -> id_transform [label="column id", style=dashed];

    subgraph cluster_legend {
        label="Legend"; style=rounded; color="#bbbbbb";
        required [label="Required", style="rounded,filled"];
        optional [label="Optional", style="rounded,dashed,filled"];
        required -> optional [style=invis];
    }
}
```

Only two things are required: the McStas events and at least one output. All
other steps are optional and are marked "(optional)" with a dashed outline.
The pipeline only runs if at least one dataset or attribute uses it.

The stages run in this order, one batch of events at a time:

- **Filter zeros**: {func}`event_source(..., filter_zeros=True) <mcstastox.event_source>` drops events whose
  weight is zero.
- **Preprocess**: {meth}`events.preprocess(callback, schema=...) <mcstastox.EventSource.preprocess>` runs your function
  on each batch. It can drop events or compute new columns, such as pixel IDs
  from positions. See [Preprocess events before sampling](#preprocess-events-before-sampling).
- **Sample**: {meth}`events.sample(...) <mcstastox.EventSource.sample>` turns weighted events
  into unit-weight events, either a fixed number or those of a given measuring
  time. See [Sample events](#sample-events).
- **Split into outputs**: every {meth}`copy_from(events[name]) <mcstastox.NodeProxy.copy_from>` takes one column of
  the same stream. All outputs of one source receive the same events in the same
  order, so row *i* describes the same neutron in every dataset.
- **Transform**: each output can convert its own column independently, for
  example {meth}`events["t"].convert_units("s", "us") <mcstastox.EventColumn.convert_units>` for one dataset and
  {meth}`events["id"].map_values(...) <mcstastox.EventColumn.map_values>` for another. A multi-column
  {meth}`events.transform(...) <mcstastox.EventSource.transform>` can feed several outputs and is computed once per
  batch. Transforms keep every event and its order. See
  [Compute columns after sampling](#compute-columns-after-sampling).
- **Statistics**: when the source is sampled, the effective duration of the
  sample and its total weight can be written into the file with
  {meth}`set_from_result <mcstastox.NodeProxy.set_from_result>`. They belong to the source, not to one output, so every
  output of the source shares them.

Creating the pipeline doesn't read any events. The pipeline only runs during
`write_nexus`, and only if a dataset or attribute uses it. For example, if you
define a sampled source but never call `copy_from` or `set_from_result` with
it, no events are read or sampled.

## Write events for one detector

This is the most common task: write one detector's events in the
[`NXevent_data`](https://manual.nexusformat.org/classes/base_classes/NXevent_data.html)
format, so that software such as ScippNexus reads them as events.

`NXevent_data` groups events by neutron pulse. A McStas simulation usually has
no pulse structure, so this example puts all events in a single pulse starting
at `start_time`, and stores each event's McStas time `t` as its time in that
pulse:

```python
import mcstastox as mx

start_time = "2026-01-01T00:00:00Z"

recipe = mx.create_empty_recipe()
entry = recipe.add_group("/entry", nx_class="NXentry")
entry.add_dataset("title", "Simulated detector events")
entry.add_dataset("start_time", start_time)
duration = entry.add_dataset("duration", dtype="float64", units="s")

events = mx.event_source(component_name="detector", variables=("id", "t")).sample(
    mx.ReservoirSampling(n_samples=100_000, seed=42)
)

detector = entry.add_group("events", nx_class="NXevent_data")
detector.add_dataset("event_id", dtype="int32").copy_from(events["id"])
detector.add_dataset("event_time_offset", dtype="float64", units="us").copy_from(
    events["t"].convert_units("s", "us", dtype="float64")
)
time_zero = detector.add_dataset("event_time_zero", [0], units="ns")
time_zero.attrs["offset"] = start_time
detector.add_dataset("event_index", [0])
duration.set_from_result(events, "effective_duration")

recipe.validate().raise_if_errors()
report = mx.write_nexus(recipe, "simulated.nxs", source="simulation/mccode.h5")
```

Line by line:

- {func}`event_source(...) <mcstastox.event_source>`{meth}`.sample(...) <mcstastox.EventSource.sample>` reads `id` and `t` from the `detector`
  component and samples 100 000 unit-weight events. The weight `p` is read
  automatically for sampling.
- `event_id` receives the McStas pixel IDs. If the instrument numbers its
  pixels differently, renumber them with {meth}`map_values <mcstastox.EventColumn.map_values>`; see
  [Compute columns after sampling](#compute-columns-after-sampling).
- `event_time_offset` receives `t`, converted from seconds (McStas) to
  microseconds. The `units="us"` label matches the converted values.
- `event_time_zero = [0]` and `event_index = [0]` describe one pulse that starts
  at `start_time` and contains every event.
- `duration` receives the sample's effective duration; see
  [Sample events](#sample-events).

To write into a template file instead, take the event datasets from the
recipe (`recipe["/entry/detector_1/events/event_id"]`) instead of adding them,
and bind them the same way.

## Sample events

A McStas event is a weighted ray, while a measured event is one neutron.
Sampling converts the first into the second: it produces unit-weight events,
choosing each McStas event in proportion to its weight. An event can be chosen
more than once.

Sample an event source by calling its {meth}`.sample() <mcstastox.EventSource.sample>`
method with one of two sampling models. Either returns a new, sampled source:

```python
events = mx.event_source(component_name="detector", variables=("id", "t"))

# A fixed number of events:
fixed = events.sample(mx.ReservoirSampling(n_samples=100_000, seed=42))

# The events of a 60 second measurement:
one_minute = events.sample(mx.PoissonSampling(measurement_time=60, seed=42))
```

{class}`ReservoirSampling <mcstastox.ReservoirSampling>`
: Draws exactly `n_samples` events, with replacement. The whole sample is kept
  in memory and written once all McStas events have been read. Use it when you
  need a given number of events.

{class}`PoissonSampling <mcstastox.PoissonSampling>`
: Simulates a measurement of `measurement_time` seconds. Each McStas event
  with weight `w` appears a random number of times, drawn from a Poisson
  distribution with mean `w × measurement_time`; most appear zero times or
  once. The number of events is random, about `sum(weights) ×
  measurement_time`. Events are written chunk by chunk as they are read, so
  memory does not grow with the number of events. Use it to simulate a given
  measuring time, or for samples too large for memory. The weights must be
  count rates in neutrons per second.

Options of both models:

- `seed` makes the sample reproducible for the same input file and settings.
- The weights are read from `p`. For another column, pass the same
  `weight_key` to `event_source` and the sampling model.
- `ordered=True` (`ReservoirSampling` only) keeps the sampled events in the
  order they were read. `PoissonSampling` always keeps that order. Neither is
  time order.

### Reuse one sampled object for matching columns

Every `.sample(...)` call creates a separate sampled source, and each one is
sampled on its own when the file is written. To keep columns matched row by
row, call `.sample(...)` once and take every column from that object:

```python
sampled = events.sample(mx.ReservoirSampling(n_samples=100_000, seed=42))
recipe["/entry/events/event_id"].copy_from(sampled["id"])
recipe["/entry/events/event_time_offset"].copy_from(sampled["t"])
```

Here row *i* of `event_id` and row *i* of `event_time_offset` describe the same
neutron. Be aware that this is not the case if you sample the same source
several times. Avoid this pattern unless you want independent samples:

```python
# Usually a mistake: two independent samples, so rows no longer match.
sampled_ids = events.sample(mx.ReservoirSampling(n_samples=100_000))
sampled_times = events.sample(mx.ReservoirSampling(n_samples=100_000))
recipe["/entry/events/event_id"].copy_from(sampled_ids["id"])
recipe["/entry/events/event_time_offset"].copy_from(sampled_times["t"])
```

:::{warning}
This draws two independent samples, so the IDs and times in the same row
belong to different neutrons. Detector images and time spectra each look
right on their own, but every correlation between pixel and time is lost.

With the same `seed`, both samples happen to come out identical and the
columns line up. Don't rely on that: changing one seed, or sampling settings,
breaks it without an error.
:::

Separate samples are only useful when the outputs should be independent, for
example two output files with different sample sizes. {meth}`validate() <mcstastox.NexusRecipe.validate>` warns when
datasets in the same group come from different sampled objects.

### Effective duration

If the McStas weights are count rates (neutrons per second), the sampled events
correspond to a measurement of a certain duration, the effective duration:

- with `PoissonSampling` it is exactly `measurement_time`;
- with `ReservoirSampling` it is `n_samples / sum(weights)` seconds, with an
  uncertainty that comes from the McStas weights.

Write it with
{meth}`set_from_result(events, "effective_duration") <mcstastox.NodeProxy.set_from_result>`.
Other statistics are listed in {class}`mcstastox.SourceResult`. With
`ReservoirSampling`, when no event has a positive weight there is no duration,
and writing fails unless you pass a function that supplies a fallback:

```python
duration.set_from_result(
    events,
    lambda result: result.effective_duration or 0.0,
)
```

## Preprocess events before sampling

Some instruments need events accepted, rejected or relabelled *before*
sampling. An example is a detector simulated with an absorption logger, which
records absorption positions but no pixel IDs. Each event must be assigned to a
pixel, and events outside the active volume dropped. Doing this before sampling
means the sample is drawn only from events the detector would record.

{meth}`preprocess <mcstastox.EventSource.preprocess>` runs your function on each batch of events:

```python
def assign_pixels(columns):
    pixel_ids, accepted = voxelize(columns["x"], columns["y"], columns["z"])
    return {
        "p": columns["p"][accepted],
        "id": pixel_ids[accepted],
        "t": columns["t"][accepted],
    }


events = (
    mx.event_source(component_name="logger", variables=("p", "x", "y", "z", "t"))
    .preprocess(
        assign_pixels,
        schema={"p": "float64", "id": "int64", "t": "float64"},
        description="Assign pixels from absorption positions",
    )
    .sample(mx.ReservoirSampling(n_samples=100_000, seed=42))
)
recipe["/entry/events/event_id"].copy_from(events["id"])
```

Here `voxelize` stands for your own geometry code, which returns a pixel ID and
an accepted flag for each position. The function must follow a few rules,
because the writer can check the shape of its output but not its meaning:

- It receives a dict of read-only arrays: all columns of the stage.
- It returns a dict with exactly the keys of `schema`, as equally long
  one-dimensional arrays.
- It may drop events, but must keep the rest in their original order and must
  not duplicate them.
- It must pass the weights of kept events through **unchanged**. The sampler
  then sees the accepted intensity, and `effective_duration` refers to the
  accepted events.
- It must give the same result however the events are split into batches.

Stages can be chained by calling `preprocess` again. Preprocessing must come
before `sample`.

## Compute columns after sampling

Output datasets often need values that differ from the McStas variables:
times in other units, pixels numbered like the real detector, or a calibration
correction. These calculations run after sampling and keep every event in
order.

Columns have methods for common cases. Each returns a new column, so they can
be chained:

```python
event_time_us = events["t"].convert_units("s", "us", dtype="float64")
pixel = events["id"].map_values({0: 1001, 1: 1002, 2: 1010}, dtype="int64")
shifted = events["t"].offset(-0.001).scale(1e6, dtype="float64")
```

- {meth}`convert_units(from_unit, to_unit) <mcstastox.EventColumn.convert_units>` converts between `s`, `ms`, `us`, `ns`,
  `ps` or between `m`, `cm`, `mm`, `um`, `nm`, `angstrom`.
- {meth}`map_values(mapping) <mcstastox.EventColumn.map_values>` renumbers values. An ID missing from `mapping` is an
  error, unless `missing="keep"`.
- {meth}`scale(factor) <mcstastox.EventColumn.scale>` and {meth}`offset(value) <mcstastox.EventColumn.offset>` multiply and add.
- {meth}`map(function, dtype=...) <mcstastox.EventColumn.map>` applies your own function to one column.

For a calculation that needs several columns, use {meth}`transform <mcstastox.EventSource.transform>`. The function
gets the columns named in `inputs` and returns the columns in `schema`:

```python
def correct_times(columns):
    return {"time": columns["t"] - 1e-6 * (columns["id"] % 2)}


corrected = events.transform(
    correct_times,
    inputs=("id", "t"),
    schema={"time": "float64"},
    description="Odd-pixel time correction",
)
recipe["/entry/events/event_time_offset"].copy_from(
    corrected["time"].convert_units("s", "us", dtype="float64")
)
```

To write several columns as one two-dimensional dataset, copy the source or
transform and name the columns:

```python
recipe.add_dataset("/entry/event_table", dtype="float64").copy_from(
    events, columns=("id", "t")
)
```

## Read other data from the McStas file

Besides events, you may want instrument parameters, the simulation name, or
other datasets from the McStas file.

To copy a dataset as it is, give its absolute path to {meth}`copy_from <mcstastox.NodeProxy.copy_from>`. Large
datasets are copied in batches:

```python
recipe.add_dataset("/entry/simulation/wavelength").copy_from(
    "/entry1/simulation/Param/wavelength"
)
```

To compute a small value, use {meth}`set_from <mcstastox.NodeProxy.set_from>` with a function. While writing, the
function is called with a {class}`SourceContext <mcstastox.SourceContext>`: an object for reading the McStas
file. Its main methods are:

- {meth}`source.read(path) <mcstastox.SourceContext.read>`: read a dataset by absolute path, for example
  `"/entry1/simulation/Param/wavelength"`;
- {meth}`source.read_text(path) <mcstastox.SourceContext.read_text>`: read a text dataset as Python strings;
- `source.entry.read(name)`: read relative to the selected entry, such as
  `/entry1`.

```python
recipe["/entry/title"].set_from(
    lambda source: "Simulation of "
    + source.read_text("/entry1/instrument/name", selection=0),
    description="Title from the McStas instrument name",
)
```

The same `SourceContext` is useful for exploring a McStas file:

```python
with mx.SourceContext("simulation/mccode.h5") as source:
    print(source.read_text("/entry1/instrument/name", selection=0))
```

McStas scans write one entry per scan point. Choose one with
`write_nexus(..., entry_number=2)`.

## Check and write the file

Before writing, check the recipe with {meth}`validate <mcstastox.NexusRecipe.validate>`. Pass the McStas file to also check
everything the recipe reads from it:

```python
report = recipe.validate(source="simulation/mccode.h5")
for diagnostic in report.diagnostics:
    print(diagnostic.severity, diagnostic.path, diagnostic.message)
report.raise_if_errors()
```

With `source`, {meth}`validate <mcstastox.NexusRecipe.validate>` checks that the McStas components, variables and
datasets you use exist, that preprocessing schemas fit, and that values can be
cast to their output dtypes. It reads only metadata, so it is quick even for
large files, and no events are read or sampled. Without `source`, only the
recipe itself is checked; `write_nexus` always runs the full checks before it
starts writing. The same recipe can be checked against several McStas files.

- **Errors** block writing.
- **Warnings** point at likely mistakes, such as a very large retained dataset.
- **Info** notes explain expected consequences of an edit, for example that a
  change to a hard-linked group appears under all of its paths.

Then write the file with {func}`write_nexus <mcstastox.write_nexus>`:

```python
report = mx.write_nexus(recipe, "simulated.nxs", source="simulation/mccode.h5")
print(report.sources[events].n_selected)
print(report.destinations["/entry/events/event_id"].shape)
```

- The file is written to a temporary file next to the output and only renamed
  when everything has succeeded, so a failed write never leaves a partial file.
- An existing output is only replaced with `overwrite=True`.
- `validators=check` runs your function on the finished file before it is
  published; raise an exception to reject it.
- `progress=print` reports each stage of a long write.

The returned report holds the statistics of each event source, what was
written to each event dataset, and all diagnostics.

## Move nodes and keep links working

Template files and McStas files sometimes need to be reorganized: a group
renamed, or data moved to where the target software looks for it.
{meth}`recipe.move <mcstastox.NexusRecipe.move>` relocates a node. With `repair_links=True` it also updates soft
links and NeXus `target` attributes that pointed to the old path:

```python
recipe.move("/entry/data", "/entry/detector_1", repair_links=True)
```

Use {meth}`recipe.create_link(path, target) <mcstastox.NexusRecipe.create_link>` to make an extra path to an existing
object.

## Before using the file

The writer moves and converts values exactly as instructed; it doesn't know what
the instrument software expects. Before relying on a file, check:

- Do the numbers match their `units` attributes?
- Do the event IDs match the instrument's pixel numbering and geometry?
- Are the pulse times and event indexes what the software expects?
- Does the retained metadata describe the simulation, not the template's
  measurement?

Then load the file in the target software. [Guarantees and
limitations](limits.md) lists what the writer does and does not
check.
