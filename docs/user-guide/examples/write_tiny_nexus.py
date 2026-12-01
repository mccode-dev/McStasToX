"""Write and reopen a tiny synthetic NeXus event file."""

from pathlib import Path

import h5py
import numpy as np

import mcstastox as mx

output = Path("tiny-events.nxs")
start = "2026-01-01T00:00:00Z"

# Describe the layout: an NXentry with metadata and one NXevent_data group.
recipe = mx.create_empty_recipe()
entry = recipe.add_group("/entry", nx_class="NXentry")
entry.add_dataset("title", "Synthetic two-pulse event data")
entry.add_dataset("start_time", start)

events = entry.add_group("events", nx_class="NXevent_data")
events.add_dataset("event_id", np.array([10, 11, 10], dtype="int32"))
events.add_dataset("event_time_offset", np.array([12, 25, 18]), units="us")
time_zero = events.add_dataset("event_time_zero", np.array([0, 20]), units="ms")
time_zero.attrs["offset"] = start
events.add_dataset("event_index", np.array([0, 2], dtype="int64"))

# Check the recipe, then write the file.
recipe.validate().raise_if_errors()
report = mx.write_nexus(recipe, output)

# Reopen the file with h5py and check two datasets.
with h5py.File(output, "r") as written:
    event_group = written["/entry/events"]
    assert event_group["event_id"][()].tolist() == [10, 11, 10]
    assert event_group["event_index"][()].tolist() == [0, 2]
print(f"Wrote {report.output}")
