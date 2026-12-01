# Custom NeXus API

Functions and classes for writing custom NeXus files. Import them from
`mcstastox`. For explanations and examples see the
[guide](../user-guide/custom_nexus/guide.md).

```{eval-rst}
.. currentmodule:: mcstastox
```

## Recipes

Build a recipe, then write it with {func}`write_nexus`.

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus

   create_recipe
   create_empty_recipe
   write_nexus
```

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus
   :template: class-template.rst

   NexusRecipe
   NodeProxy
   AttributeProxy
```

## McStas events

Describe which McStas events to read and how to process them.

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus

   event_source
```

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus
   :template: class-template.rst

   EventSource
   EventColumn
   EventTransform
   ReservoirSampling
   PoissonSampling
```

## Reading the McStas file

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus
   :template: class-template.rst

   SourceContext
```

## Reports and diagnostics

Returned by {meth}`NexusRecipe.validate`, {meth}`NexusRecipe.retained_datasets`
and {func}`write_nexus`.

```{eval-rst}
.. autosummary::
   :toctree: ../generated/custom_nexus
   :template: class-template.rst

   ValidationReport
   Diagnostic
   RetainedDataset
   WriteReport
   SourceResult
   DestinationResult
   ProviderMapping
   ProgressUpdate
   ChunkOperation
   ColumnOperation
```
