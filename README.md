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

This data can then be loaded to a simple scipp object with:

```
import mcstastox
with mcstastox.Read(file_path) as loaded_data:
    scipp_data = loaded_data.export_scipp_simple(source_name="source", sample_name="sample_position")
```

This data can also  be loaded to a scipp data group with:
```
import mcstastox
with mcstastox.Read(file_path) as loaded_data:
    scipp_data_group = loaded_data.export_scipp(source_name="source", sample_name="sample_position")
```

This takes less space and events are already grouped by pixel ids

For scanned simulations with multiple entries in the HDF5 file, the first
entry is loaded by default. Select another entry using its one-based number:

```
with mcstastox.Read(file_path, entry_number=2) as loaded_data:
    print(loaded_data.get_number_of_entries())
    print(loaded_data.get_instrument_parameters())
```

Weighted McStas events can be converted to normal unit-weight events while
exporting by passing sampling settings. Sampling is performed as a stream, so
only the requested number of events is kept in memory:

```
import mcstastox

settings = mcstastox.SamplingSettings(n_samples=100_000, seed=42)
with mcstastox.Read(file_path) as loaded_data:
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

## Custom NeXus Output

Describe a custom output with `create_template(reference_file)` or
`create_empty_template()`, then write it with `write_nexus`. Templates record
instructions without modifying their reference files. A fresh template starts
with an `NXroot` group, and `add_dataset(..., units="s")` labels values in
seconds without converting them. Shared event sources
can preprocess raw columns to derive IDs/reject rows before sampling, then
populate aligned destination arrays or tables through row-preserving multicolumn
transforms, ID mappings, and unit conversions. Sampling-result metadata uses
accepted weights. Retained-data audits and summaries help inspect and clean
experimental reference files before writing.

Start with [Custom NeXus: Concepts](docs/user-guide/custom_nexus_concepts.md),
or run [Quick Start: Write a NeXus Event File](docs/user-guide/custom_nexus_quickstart.md)
without a simulation. See [Custom NeXus Files](docs/user-guide/custom_nexus.md)
for recipes, supported HDF5 features, and memory limits. Sampling uses the existing sampler
and retains the requested sample in memory; output batching does not remove
that cost. Only NumPy and h5py are required.
