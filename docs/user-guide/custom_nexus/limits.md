# Guarantees and Limitations

This page collects, in one place, what the custom NeXus writer guarantees,
what it leaves to you, and where its limits are. The
[guide](guide.md) links here instead of repeating these points.

## What the writer guarantees

**Inputs are never modified.** The template file and the McStas file are only
read. The output must be a different file; writing to an input path is an
error.

**Output is all or nothing.** The file is written to a temporary file in the
output directory and renamed to the output name only after everything,
including your validators, has succeeded. If anything fails, an existing output
file is left untouched. An existing output is only replaced with
`overwrite=True`.

**Aligned events.** All datasets bound to the same event source receive the
same events in the same order, whether or not the source is sampled. Transforms
and column methods keep every event and its position.

**Checked conversions.** Values written to an integer dataset must be whole
numbers that fit the type, and pixel IDs missing from a `map_values` table are
errors. Nothing is silently rounded, truncated or dropped.

**Nothing runs early.** Building, validating and summarizing a recipe reads
only metadata, also when `validate(source=...)` checks it against a McStas
file. Callbacks run and events are read only during `write_nexus`.

**Reusable recipes.** A recipe can be written many times. Each write reads the
inputs again and samples afresh.

## What is left to you

The writer moves and converts values as instructed. It doesn't know what the
target software expects, so these are your responsibility:

- **Units.** A `units` attribute is a label. Setting it does not convert values,
  and converting values with `convert_units` does not set it.
- **Pulse structure.** `event_time_zero` and `event_index` are never inferred
  from McStas times; write them explicitly, as in
  [Write events for one detector](guide.md#write-events-for-one-detector).
  `ordered=True` keeps read order, which is not time order.
- **Detector numbering and geometry.** McStas pixel IDs are written as they are
  unless you map them. The writer doesn't check them against the instrument
  geometry.
- **Retained metadata.** Everything kept from a template file still describes
  the template's measurement (run number, sample, times) until you change it.
- **Callbacks.** The writer checks the names, lengths and types that your
  `preprocess`, `transform` and `map` functions return. It cannot check that
  they keep events matched up, that weights are unchanged, or that the result
  is independent of batch size.
- **Final check.** A clean `validate()` and a clean
  [Chexus](https://scipp.github.io/chexus/) report do not prove that the
  target software reads the file correctly. Load a test file in that software.

## Sampling and its statistics

- `ReservoirSampling` is weighted reservoir sampling **with replacement**:
  exactly `n_samples` events, each of weight one, and an input event can be
  drawn more than once.
- `PoissonSampling` is Poisson thinning: each input event appears a
  Poisson-distributed number of times with mean `weight × measurement_time`.
  The number of output events is random. It assumes the weights are count
  rates in neutrons per second.
- `total_weight` and `total_weight_variance` are the sum of the weights and of
  the squared weights of all events offered to the sampler, after filtering
  and preprocessing.
- The effective duration is `measurement_time` for `PoissonSampling`, with
  variance zero, and `n_samples / total_weight` for `ReservoirSampling`. It is
  a measuring time in seconds only when the weights are count rates in
  neutrons per second.
- If preprocessing drops events, the statistics describe the accepted events.
  Do not rescale the kept weights to the original total.
- With `ReservoirSampling` and no positive weight there is no duration.
  `set_from_result` then fails unless you supply a fallback function.
- The simulated duration stored by McStas, the effective duration of a sample,
  and the time span of a pulse structure are different quantities.
- A fixed `seed` reproduces the sample for the same input file, components,
  settings, filtering and preprocessing. With `ReservoirSampling` it also
  needs the same `read_chunk_size`; `PoissonSampling` gives the same events for
  any chunk size. Changing `write_chunk_size` never changes the sample.
- Each event source has one weight column. `filter_zeros` and sampling both use
  it.

## Memory and file size

- Copies of ordinary datasets, and unsampled events, are streamed in batches,
  so input and output files can be larger than memory.
- **`ReservoirSampling` keeps the whole sample in memory**: about
  `n_samples × number of columns × 8 bytes`, plus temporary copies. Smaller
  write batches do not reduce this.
- `PoissonSampling` is streamed like unsampled events: memory depends on the
  batch sizes, not on the number of output events.
- The McStas reader loads all variables of each read batch, even those you
  didn't request. A smaller `read_chunk_size` reduces this.
- Batch sizes count rows for events and elements for other copies; they are
  not byte limits. Lookup tables and your callbacks use extra memory.
- `retained_datasets()` reports sizes in the template file. Allocated storage is
  not a prediction of the output size.

## HDF5 features that are not supported

These template-file features cannot be copied safely. Validation reports them,
and they must be removed or replaced before writing:

- object and region references, in datasets or attributes;
- virtual datasets and datasets with external raw storage;
- null dataspaces and non-text variable-length data;
- top-level HDF5 array datatypes (array fields inside compound types work);
- groups that contain themselves through hard links.

External links are kept but not followed or checked; the output depends on the
linked file. A relative external link must be replaced with an absolute one:
delete it, then use
`recipe.create_link(path, h5py.ExternalLink("/absolute/file.nxs", "/target"))`.

## Not provided

The writer is deliberately general. These need instrument-specific code:

- instrument geometry and pixel numbering;
- sorting events by time or pixel;
- building pulse structures or event indexes from McStas times;
- splitting events into several detector banks;
- generating events from histograms;
- combining events from several McStas files.

## Publishing details

- The temporary file is synced to disk before it is renamed, but the directory
  is not, so after a system crash the new name may be lost.
- If the temporary file cannot be removed after a successful write, the report
  contains a warning that names the leftover file. A leftover temporary file
  from an interrupted write can be deleted once no write is running.
