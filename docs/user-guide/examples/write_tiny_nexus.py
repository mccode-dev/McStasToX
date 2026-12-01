"""Write and reopen a tiny synthetic NeXus event file."""

from pathlib import Path

import h5py
import numpy as np

import mcstastox as mx

output = Path("tiny-events.nxs")
start = "2026-01-01T00:00:00Z"

template = mx.create_empty_template()
entry = template.add_group("/entry", nx_class="NXentry")
entry.add_dataset("title", value="Synthetic two-pulse event data")
entry.add_dataset("start_time", value=start)

events = entry.add_group("events", nx_class="NXevent_data")
events.add_dataset("event_id", value=np.array([10, 11, 10], dtype="int32"))
events.add_dataset("event_time_offset", value=np.array([12, 25, 18]), units="us")
time_zero = events.add_dataset("event_time_zero", value=np.array([0, 20]), units="ms")
time_zero.attrs["offset"] = start
events.add_dataset("event_index", value=np.array([0, 2], dtype="int64"))

template.validate().raise_if_errors()
report = mx.write_nexus(template, output)

with h5py.File(output, "r") as written:
    event_group = written["/entry/events"]
    np.testing.assert_array_equal(event_group["event_id"][()], [10, 11, 10])
    np.testing.assert_array_equal(event_group["event_index"][()], [0, 2])
print(f"Wrote {report.output}")  # noqa: T201
