# Quick Start: Write a NeXus Event File

Write and reopen a three-event NeXus file without running McStas or downloading
data. This builds on [Custom NeXus: Concepts](custom_nexus_concepts.md) and
uses McStasToX, NumPy and h5py.

## What we will write

The example starts from an empty template and uses literal values, so it needs
neither a reference file nor a McStas source. Its output has this HDF5 tree:

```text
/
└── entry (NXentry)
    ├── title
    ├── start_time
    └── events (NXevent_data)
        ├── event_id
        ├── event_time_offset
        ├── event_time_zero
        └── event_index
```

The [`NXevent_data`](https://manual.nexusformat.org/classes/base_classes/NXevent_data.html)
group describes two synthetic pulses. `event_time_zero` gives their times (0 and
20 ms from the `offset` timestamp). `event_index` gives the zero-based index of
the first event in each pulse: the first pulse has two events and the second
has one. The three `event_time_offset` values are in microseconds relative to
their respective pulses. The IDs are invented; this file has no detector geometry
and does not claim conformance to a NeXus application definition.

The empty template supplies an editable root `NX_class="NXroot"`; a
reference-based template instead retains its reference root attributes.
The script creates the groups with `nx_class=...`, adds datasets with optional
`units=...` labels and other attributes, validates the template and writes it.
The units labels do not convert values. It then opens the same paths
with h5py and checks two datasets. In h5py, `written["/entry/events"]` selects
the group and `event_group["event_id"][()]` reads the dataset's values.

## Write and reopen the file

Download {download}`write_tiny_nexus.py <examples/write_tiny_nexus.py>`
and run `python write_tiny_nexus.py` in a writable directory. It creates
`tiny-events.nxs`. To run it again, remove the example output or choose another
filename; `write_nexus` does not overwrite an existing file by default.

````{dropdown} Full example source
```{literalinclude} examples/write_tiny_nexus.py
:language: python
```
````

## Check the output with Chexus

[Chexus](https://scipp.github.io/chexus/) checks the written file for NeXus
structure, metadata, and unit issues. With Chexus available, run this from the
directory containing `tiny-events.nxs`:

```sh
chexus --exit-on-fail tiny-events.nxs
```

The example should report zero violations.

`template.validate()` checks the template instructions before writing.
Chexus checks the resulting file. A clean report covers the checks Chexus runs;
it does not certify conformance to an application definition. For instrument
or facility output, check the relevant
[NeXus application definition and validation tools](https://manual.nexusformat.org/validation.html)
and try the file in your target analysis software.

## Optional: verify pulse grouping with ScippNexus

[ScippNexus](https://scipp.github.io/scippnexus/) can interpret the event data
as pulse-grouped events. With ScippNexus available, run this Python code in the
directory containing `tiny-events.nxs`:

```python
import scipp as sc
import scippnexus as snx

with snx.File("tiny-events.nxs") as nexus:
    events = nexus["entry/events"][()]

assert isinstance(events, sc.DataArray)
assert events.bins.size().values.tolist() == [2, 1]
```

This readback confirms that ScippNexus interprets the file as two pulses with
two events in the first pulse and one in the second.

## Next steps

- Use [Custom NeXus Files](custom_nexus.md) to bind real event columns, sample
  events, or retain metadata from an existing file.
- Run [Write Sampled Events to a Custom NeXus File](custom_nexus_demo.ipynb)
  to generate a small simulation and write its events. It needs McStas with
  NeXus output and McStasScript.
- Read [Custom NeXus: Concepts](custom_nexus_concepts.md) for sampling, memory, and timing
  assumptions, or consult the [API reference](../api-reference/custom_nexus.md).
