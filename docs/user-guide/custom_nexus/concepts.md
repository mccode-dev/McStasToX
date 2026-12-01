# Concepts

## Why custom NeXus files?

McStas and real instruments both write [NeXus](https://manual.nexusformat.org/)
files, but they organize the data differently. Data-reduction and analysis
software written for an instrument expects that instrument's layout: its paths,
metadata, detector numbering and event format. It usually cannot read a McStas
NeXus file directly.

The custom NeXus writer closes that gap. It writes McStas results into the
layout that the instrument software expects, so simulated data can go through
the same reduction as measured data.

## The approach: a template file and a recipe

You rarely need to design the target layout from scratch. Usually there is a
**template file**: an existing NeXus file that is known to work with the target
software, such as a measured data file or an empty skeleton file from the
facility.

From the template file you build a **recipe**. The recipe starts as a copy of
the template file's structure and contents. You then edit it:

- change or add metadata directly, for example a title or a sample name;
- remove data that does not belong in a simulated file, such as old events;
- map McStas data into it, for example detector events, pixel IDs and times.

Writing the recipe combines the template file, the McStas file and your edits
into a new NeXus file. Neither input file is modified.

```{graphviz}
:alt: The template file becomes a recipe; write_nexus combines the recipe with the McStas file into a new NeXus file.
:align: center

digraph inputs {
    rankdir=LR;
    template [label="Template file\n(layout known to work)"];
    recipe [label="Recipe\n(template structure +\nyour edits and mappings)"];
    mcstas [label="McStas NeXus file\n(simulated events and data)"];
    write [label="write_nexus()", shape=ellipse, style=solid];
    output [label="New NeXus file\n(readable by instrument software)", style="rounded,bold"];
    template -> recipe -> write;
    mcstas -> write;
    write -> output;
}
```

If there is no template file, you can start from an empty recipe and add every
group and dataset yourself. The [quick start](quickstart.md) does
this.

## Vocabulary

Template file
: An existing NeXus file whose layout the output should follow. Created with
  `mcstastox.create_recipe(template_path)`.

Recipe
: A `NexusRecipe`: the instructions for the output file. Editing a recipe does
  not change any file; nothing is written until `mcstastox.write_nexus(...)`.

McStas file
: The NeXus file written by a McStas simulation. It is passed to
  `write_nexus(..., source=...)`, because it is the source of the simulated
  data.

Binding
: An instruction that fills a dataset or attribute while writing: a literal
  value, a copy of McStas data, or a value computed from the McStas file.

Event source
: A description of which McStas events to read, created with
  `mcstastox.event_source(...)`. Its columns, such as `events["t"]`, can be
  bound to output datasets.

## A short HDF5 refresher

NeXus files are HDF5 files. An HDF5 file is a tree:

- **groups** contain other groups and datasets, like folders;
- **datasets** hold arrays of values;
- **attributes** are small named values attached to a group or dataset.

Paths such as `/entry/events/event_id` locate a node in the tree. A NeXus group
has an `NX_class` attribute that says what it contains, for example `NXentry`
or `NXevent_data`. The group's name and its class are different things:

```{graphviz}
:alt: Tree with root group, entry group of class NXentry, events group of class NXevent_data, and its datasets.
:align: center

digraph tree {
    rankdir=TB;
    node [style=solid];
    root [label="/ (root)"];
    entry [label="entry\ngroup, NX_class = NXentry"];
    events [label="events\ngroup, NX_class = NXevent_data"];
    id [label="event_id\ndataset", style=rounded];
    tof [label="event_time_offset\ndataset, units = us", style=rounded];
    root -> entry -> events;
    events -> id;
    events -> tof;
}
```

The same vocabulary is used by [h5py](https://docs.h5py.org/en/stable/quick.html),
which you can use to open and inspect any output file.

## Where to go next

- [Quick start](quickstart.md): write and reopen a small event file
  in a few lines, without McStas.
- [Guide](guide.md): one section per task, from loading a template file
  to writing sampled McStas events.
- [Example notebook](mcstas_example.ipynb): run a McStas simulation and
  write its events in two layouts.
- [Guarantees and limitations](limits.md): what the writer checks,
  what it leaves to you, and how much memory it needs.
- [API reference](../../api-reference/custom_nexus.md): every function and class.
