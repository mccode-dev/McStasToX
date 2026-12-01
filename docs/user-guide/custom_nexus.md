# Custom NeXus: Guide

This guide is organized by task. Each section explains when you need it and
shows a short example. Read [Concepts](custom_nexus_concepts.md) first if the
terms *template file* and *recipe* are new, and try the
[quick start](custom_nexus_quickstart.md) to see a complete script.

All examples use `import mcstastox as mx`.

## Start a recipe from a template file

Reduction software for an instrument reads files in that instrument's layout.
The easiest way to match it is to start from a file the software already reads:
the **template file**. This can be a measured data file or an empty skeleton
file from the facility.

`mx.create_recipe(template_path)` gives you a recipe that contains the template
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

Without a template file, start from `mx.create_empty_recipe()` and build every
group yourself, as in the [quick start](custom_nexus_quickstart.md).

## Get an overview of the template file

A measured template file often holds data that doesn't belong in a simulated
file. Old event data is the usual example, and it can be large. Before mapping
McStas data in, find out what the template file contains and decide what to
keep.

`recipe.retained_datasets()` lists every dataset that will be copied unchanged,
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
data reachable through the others. List them with `aliases`:

```python
print(recipe.aliases("/entry1/data/detector_events"))
```

`recipe.summary()` prints the whole recipe: each node, where its content comes
from, and your edits.

## Edit metadata

Metadata such as the title, sample name or start time usually has to describe
the simulation instead of the template's measurement.

`recipe[path]` returns the group or dataset at `path`. Set dataset values with
`set_value` and attributes with `attrs`:

```python
recipe["/entry/title"].set_value("Simulated run")
recipe["/entry/sample/name"].set_value("Vanadium (simulated)")
recipe["/entry/instrument"].attrs["comment"] = "Written from McStas"
```

Add groups and datasets with `add_group` and `add_dataset`. Groups need an
explicit NeXus class, or `nx_class=None` for a plain HDF5 group:

```python
sim = recipe.add_group("/entry/simulation", nx_class="NXcollection")
sim.add_dataset("program", "McStas 3.5")
sim.add_dataset("wavelength", 1.8, units="angstrom")
```

`units=` only sets the `units` attribute; the values are not converted.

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
as the pixel `id`, the time `t` and a weight `p`. `mx.event_source` describes
which events to read. It doesn't open any file:

```python
events = mx.event_source(component_name="detector", variables=("id", "t"))
```

- `component_name` is the McStas component that recorded the events. Pass a list
  to read several components one after the other. With no name, every
  component that records pixel IDs is read.
- `variables` are the McStas variable names, used exactly as McStas stores them.

`events["id"]` and `events["t"]` are **columns**. Bind a column to an output
dataset with `copy_from`:

```python
recipe["/entry/events/event_id"].copy_from(events["id"])
```

The McStas file is given when writing:
`mx.write_nexus(recipe, "simulated.nxs", source="mccode.h5")`.

## The event pipeline

McStas events rarely go into a file unchanged. Real instruments record
unit-weight events, so the weighted McStas rays are usually **sampled**. Pixel
IDs may need to be renumbered, and times converted to other units or corrected.
Some instruments also need events dropped or pixels assigned from positions
*before* sampling. The event pipeline is where all of this happens.

```mermaid
flowchart LR
    A[McStas events] --> B["Filter zeros<br/>(optional)"]
    B --> C["Preprocess<br/>(optional)"]
    C --> D["Sample<br/>(optional)"]
    D --> E["Transform<br/>(optional)"]
    E --> F[Output datasets]
    D -. statistics .-> G["Duration and<br/>counts"]
```

The stages run in this order, one batch of events at a time:

- **Filter zeros**: `event_source(..., filter_zeros=True)` drops events whose
  weight is zero.
- **Preprocess**: `events.preprocess(callback, schema=...)` runs your function
  on each batch. It can drop events or compute new columns, such as pixel IDs
  from positions. See [Preprocess events before sampling](#preprocess-events-before-sampling).
- **Sample**: `events.sample(mx.SamplingSettings(...))` draws unit-weight events
  in proportion to their weights. See [Sample events](#sample-events).
- **Transform**: column methods such as `convert_units` and `map_values`, or
  `events.transform(...)`, compute output values from the sampled events. They
  keep every event and its order. See
  [Compute columns after sampling](#compute-columns-after-sampling).
- **Statistics**: the number of events and the effective duration of the sample
  can be written into the file with `set_from_result`.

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
    mx.SamplingSettings(n_samples=100_000, seed=42)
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

- `event_source(...).sample(...)` reads `id` and `t` from the `detector`
  component and samples 100 000 unit-weight events. The weight `p` is read
  automatically for sampling.
- `event_id` receives the McStas pixel IDs. If the instrument numbers its
  pixels differently, renumber them with `map_values`; see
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
Sampling converts the first into the second: it draws `n_samples` events, each
with probability proportional to its weight, and gives every drawn event weight
one. An event can be drawn more than once.

```python
events = mx.event_source(component_name="detector", variables=("id", "t"))
sampled = events.sample(mx.SamplingSettings(n_samples=100_000, seed=42))
```

**All bindings to the same sampled source receive the same sample.** Above,
`event_id` and `event_time_offset` both come from `events`, so row *i* in both
datasets describes the same neutron. Two separate sources, even with identical
settings, give two independent samples, so build each source once and reuse it.

- `seed` makes the sample reproducible for the same input file and settings.
- `ordered=True` keeps the sampled events in the order they were read. This is
  not time order.
- The weights are read from `p`. For another column, pass the same
  `weight_key` to `event_source` and `SamplingSettings`.

### Effective duration

If the McStas weights are count rates (neutrons per second), the sample
corresponds to a measurement of
`effective_duration = n_samples / sum(weights)` seconds. Write it with
`set_from_result(events, "effective_duration")`. Other statistics are listed in
{class}`mcstastox.SourceResult`. When no event has a positive weight there is no
duration, and writing fails unless you pass a function that supplies a
fallback:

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

`preprocess` runs your function on each batch of events:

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
    .sample(mx.SamplingSettings(n_samples=100_000, seed=42))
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

- `convert_units(from_unit, to_unit)` converts between `s`, `ms`, `us`, `ns`,
  `ps` or between `m`, `cm`, `mm`, `um`, `nm`, `angstrom`.
- `map_values(mapping)` renumbers values. An ID missing from `mapping` is an
  error, unless `missing="keep"`.
- `scale(factor)` and `offset(value)` multiply and add.
- `map(function, dtype=...)` applies your own function to one column.

For a calculation that needs several columns, use `transform`. The function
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

To copy a dataset as it is, give its absolute path to `copy_from`. Large
datasets are copied in batches:

```python
recipe.add_dataset("/entry/simulation/wavelength").copy_from(
    "/entry1/simulation/Param/wavelength"
)
```

To compute a small value, use `set_from` with a function. While writing, the
function is called with a **`SourceContext`**: an object for reading the McStas
file. Its main methods are:

- `source.read(path)`: read a dataset by absolute path, for example
  `"/entry1/simulation/Param/wavelength"`;
- `source.read_text(path)`: read a text dataset as Python strings;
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

Before writing, check the recipe:

```python
report = recipe.validate()
for diagnostic in report.diagnostics:
    print(diagnostic.severity, diagnostic.path, diagnostic.message)
report.raise_if_errors()
```

- **Errors** block writing.
- **Warnings** point at likely mistakes, such as a very large retained dataset.
- **Info** notes explain expected consequences of an edit, for example that a
  change to a hard-linked group appears under all of its paths.

Then write:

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
`recipe.move` relocates a node. With `repair_links=True` it also updates soft
links and NeXus `target` attributes that pointed to the old path:

```python
recipe.move("/entry/data", "/entry/detector_1", repair_links=True)
```

Use `recipe.create_link(path, target)` to make an extra path to an existing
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
limitations](custom_nexus_limits.md) lists what the writer does and does not
check.
