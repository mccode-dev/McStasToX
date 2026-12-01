# API Reference

```{toctree}
---
maxdepth: 1
---

custom_nexus
```

## Reading McStas data

`mcstastox.Read` opens McStas NeXus output for loading into Python; see the
[overall guide](../user-guide/overall_demo.ipynb) for its use.

```{eval-rst}
.. currentmodule:: mcstastox

.. autosummary::
   :toctree: ../generated/classes
   :template: class-template.rst

   Transfer
   SampledEventData
```

## Sampling

```{eval-rst}
.. autosummary::
   :toctree: ../generated/functions

   sample_event_chunks
```
