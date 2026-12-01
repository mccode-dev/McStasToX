# Quick Start: Write a NeXus Event File

This page writes a NeXus file with three neutron events, then reopens it. It
needs no McStas simulation and no template file, so it is the quickest way to
see how a recipe turns into a file. It uses McStasToX, NumPy and h5py; see
[Installation](installation.md).

If the terms *recipe* or *template file* are new, read
[Custom NeXus: Concepts](custom_nexus_concepts.md) first.

## What we will write

The file contains one entry with a title, a start time and an event group:

```mermaid
flowchart TD
    root["/"] --> entry["entry<br/><i>NXentry</i>"]
    entry --> title["title"]
    entry --> start["start_time"]
    entry --> events["events<br/><i>NXevent_data</i>"]
    events --> id["event_id"]
    events --> tof["event_time_offset"]
    events --> tzero["event_time_zero"]
    events --> index["event_index"]
```

The [`NXevent_data`](https://manual.nexusformat.org/classes/base_classes/NXevent_data.html)
group stores events grouped by neutron pulse:

- `event_time_zero`: the start time of each pulse. Here there are two pulses, at
  0 ms and 20 ms after the `start_time`.
- `event_index`: the position of each pulse's first event. `[0, 2]` means the
  first pulse holds events 0 and 1, and the second pulse holds event 2.
- `event_time_offset`: the arrival time of each event, in microseconds after
  the start of its pulse.
- `event_id`: the detector pixel that recorded each event.

The values are made up, and the file has no detector geometry.

## Write and reopen the file

The script below:

1. starts an empty recipe;
2. adds groups with `add_group(..., nx_class=...)` and datasets with
   `add_dataset(name, value, units=...)`;
3. checks the recipe with `validate()`;
4. writes the file with `write_nexus()`;
5. reopens the file with h5py and checks two datasets.

The `units=` argument only labels the values; it does not convert them.

Download {download}`write_tiny_nexus.py <examples/write_tiny_nexus.py>`
and run `python write_tiny_nexus.py` in a writable directory. It creates
`tiny-events.nxs`. `write_nexus` does not overwrite existing files, so delete
`tiny-events.nxs` before running the script again.

```{literalinclude} examples/write_tiny_nexus.py
:language: python
```

## Check the file with Chexus

[Chexus](https://scipp.github.io/chexus/) checks a NeXus file for common
structure, metadata and unit problems. With Chexus installed, run this in the
directory containing `tiny-events.nxs`:

```sh
chexus --exit-on-fail tiny-events.nxs
```

It should report zero violations.

`recipe.validate()` checks the recipe before writing; Chexus checks the file
after writing. Neither proves that a file meets a facility's requirements. For
that, check the relevant
[NeXus application definition](https://manual.nexusformat.org/validation.html)
and load the file in the target software.

## Optional: read the events with ScippNexus

[ScippNexus](https://scipp.github.io/scippnexus/) is one example of software
that reads `NXevent_data`. It groups the events by pulse:

```python
import scipp as sc
import scippnexus as snx

with snx.File("tiny-events.nxs") as nexus:
    events = nexus["entry/events"][()]

assert isinstance(events, sc.DataArray)
assert events.bins.size().values.tolist() == [2, 1]
```

The last line confirms two events in the first pulse and one in the second.

## Next steps

- [Guide](custom_nexus.md): start from a template file, read McStas events,
  sample them and write them in an instrument's layout.
- [Example notebook](custom_nexus_demo.ipynb): run a small McStas simulation
  and write its events.
