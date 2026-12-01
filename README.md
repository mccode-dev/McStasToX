[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)
[![PyPI badge](http://img.shields.io/pypi/v/mcstastox.svg)](https://pypi.python.org/pypi/mcstastox)
[![Conda Forge Badge](https://img.shields.io/conda/v/conda-forge/mcstastox)](https://prefix.dev/channels/conda-forge/packages/mcstastox)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](LICENSE)

# McStasToX

## About

Python package to read McStas data and export as python objects in different formats or as other files.

## DISCLAIMER: This project is still at prototype stage
The current version of the code is supposed to be a starting point to figure out how such a package should be structured, especially with regards to the API for the user. The demo notebook shows how the package can be used.

### Dependencies
The core package only depends on
- h5py
- numpy

The different export formats, such as scipp, should not be core dependencies but only used when exporting to that format.

To run the demo notebook one will need
- Recent McStas through conda (>3.5.20)
- mcstasscript
- matplotlib
- scipp
- scippneutron

```
pip install mcstastox
```

## Installation
> Note that still an early version of the package is on pip, but the API is not stable yet.

```sh
python -m pip install mcstastox
```

## Basic use
To for example export to scipp, one needs to specify which component is the source and which is the sample.

Then all monitors with pixel id's are loaded, this is purely supported by Monitor_nD with option strings such as:

```
square x bins=512 y bins=256, neutron pixel min=0 t, list all neutrons
square x bins=1024 y bins=512, neutron pixel min=131073 t, list all neutrons
```

The next pixel min should be large enough to accommodate all pixels of the previous monitors, so here above 512*256.

This data can then be loaded to a simple scipp object with the code below, where
`data_folder` is the McStas output folder that contains `mccode.h5`:

```
import mcstastox
with mcstastox.Read(data_folder) as loaded_data:
    scipp_data = loaded_data.export_scipp_simple(source_name="source", sample_name="sample_position")
```

This data can also  be loaded to a scipp data group with:
```
import mcstastox
with mcstastox.Read(data_folder) as loaded_data:
    scipp_data_group = loaded_data.export_scipp(source_name="source", sample_name="sample_position")
```

This takes less space and events are already grouped by pixel ids

For scanned simulations with multiple entries in the HDF5 file, the first
entry is loaded by default. Select another entry using its one-based number:

```
with mcstastox.Read(data_folder, entry_number=2) as loaded_data:
    print(loaded_data.get_number_of_entries())
    print(loaded_data.get_instrument_parameters())
```

Weighted McStas events can be converted to normal unit-weight events while
exporting by passing sampling settings. Sampling is performed as a stream, so
only the requested number of events is kept in memory:

```
import mcstastox

settings = mcstastox.ReservoirSampling(n_samples=100_000, seed=42)
with mcstastox.Read(data_folder) as loaded_data:
    sampled = loaded_data.export_scipp(
        source_name="source",
        sample_name="sample_position",
        sampling=settings,
    )
```

Sampling is weighted by the original event probabilities, allows repeated
events, and sets every sampled event weight to one. Set `ordered=True` to keep
the order of the input event stream. The sampled scipp object also contains a
scalar `effective_duration` coordinate. When the input weights are detector
count rates, this is `n_samples / sum(weight)` in seconds. The input weight
column defaults to `p` and can be changed with `weight_key`. Its Scipp
variance is propagated from the McStas weight variance `sum(weight**2)`.

To simulate a measurement of a given duration instead of a fixed number of
events, use `mcstastox.PoissonSampling(measurement_time=60, seed=42)`. Each
event then appears a Poisson-distributed number of times with mean
`weight * measurement_time`, and `effective_duration` is exactly the
measurement time.

## Custom NeXus Output

Instrument software usually cannot read McStas NeXus files, because McStas and
the instrument organize their files differently. McStasToX can write McStas
results in the instrument's layout, starting from a template file that the
software already reads:

```python
import mcstastox as mx

recipe = mx.create_recipe("instrument-template.nxs")
recipe["/entry/title"].set_value("Simulated run")

events = mx.event_source(component_name="detector", variables=("id", "t")).sample(
    mx.ReservoirSampling(n_samples=100_000, seed=42)
)
recipe["/entry/detector_1/events/event_id"].copy_from(events["id"])
recipe["/entry/detector_1/events/event_time_offset"].copy_from(
    events["t"].convert_units("s", "us", dtype="float64")
)

mx.write_nexus(recipe, "simulated.nxs", source="simulation/mccode.h5")
```

Start with [Quick Start: Write a NeXus Event File](docs/user-guide/custom_nexus/quickstart.md),
then see [Concepts](docs/user-guide/custom_nexus/concepts.md) and the
[Guide](docs/user-guide/custom_nexus/guide.md). Only NumPy and h5py are required.
