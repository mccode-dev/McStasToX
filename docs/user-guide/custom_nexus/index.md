# Writing Custom NeXus Files

Instrument software usually cannot read McStas NeXus files, because McStas and
the instrument organize their files differently. These pages show how to write
McStas results in the layout an instrument's software expects.

- [Concepts](concepts.md): why custom files are needed, and the template file
  and recipe approach.
- [Quick start](quickstart.md): write and reopen a small event file without
  McStas.
- [Guide](guide.md): one section per task, from loading a template file to
  writing sampled McStas events.
- [McStas example](mcstas_example.ipynb): run a small simulation and write its
  events in two layouts.
- [Guarantees and limitations](limits.md): what the writer checks, what it
  leaves to you, and how much memory it needs.

```{toctree}
---
maxdepth: 1
hidden:
---

concepts
quickstart
guide
mcstas_example
limits
```
