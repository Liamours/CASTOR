# Architecture

[Overview](../README.md) · [Development](development.md) · [Screening](screening.md) · [Placement](placement.md) · [Benchmarks](benchmarks.md)

CASTOR is a Python library. The caller controls input access, chooses the candidate population and decides where to store derived records. The diagram shows information flow. A caller can enter at any stage with inputs that satisfy its contract.

```mermaid
flowchart TD
    A[Aligned thermal and quality rasters] --> B[Geospatial sampling]
    B --> C[Paired site rankings]
    C --> D[Shortlist stability]
    D --> E[Candidate priorities]
    F[Interval counts] --> G[Exposure and feasibility]
    H[Site geometry and shade traces] --> I[Shade validation]
    G --> J[Verification replay]
    E --> J
    I --> K[Intervention comparison]
    J --> L[Locked selection]
    L --> M[Independent scoring]
    N[Withheld reference assessments] --> M
```

## Package responsibilities

| Package | Owns | Receives from the caller |
| --- | --- | --- |
| [geospatial](../src/castor_model/geospatial/) | Raster checks, thermal calibration, quality flags and footprint intersections | Aligned bands, coordinate systems, candidate points and grid definitions |
| [screening](../src/castor_model/screening/) | Ranking, cutoff ties, stratified resampling and omission checks | Paired arrays and a common candidate order |
| [placement](../src/castor_model/placement/) | Exposure bounds, projected shade and inspection schedules | Scans, geometry, permitted actions and a callback for purchased evidence |
| [evaluation](../src/castor_model/evaluation/) | Grouped splits, leakage checks, regression errors and shortlist comparisons | Group identifiers, time boundaries, observations and predictions |
| [benchmarks](../src/castor_model/benchmarks/) | Historical, tabular and image-based estimators | Prepared features, fitting settings and optional local checkpoints |

The lowest-level evaluation functions take arrays. Geospatial processing uses the spatial split utility. Screening uses thermal calibration when reporting median heat. Placement operates on its own evidence records. None of these packages imports a benchmark model. The benchmark package consumes shared raster and evaluation functions.

## Boundaries between studies

**Candidate identity.** Keep one ordered set of identifiers across methods. Several boarding points can share a raster cell. A point, an aggregation cell and a model validation block are different units. Resolve duplicate boarding-point aliases before scheduling.

**Evidence access.** Initial screening uses information available before inspection. During replay, the policy can request only a registered action. The caller holds the response until requested. Independent labels enter only after selection. Keep evaluation labels out of the callback, initial facts and priority features.

**Validation.** The geometry model compares projected masks with time-matched outlines. The replay evaluates site confirmation. The heat benchmarks evaluate prediction errors and shortlist overlap. Each branch addresses a different question and requires its own reference evidence.

**Storage.** Library functions do not manage a shared database. Treat returned identifiers, traces, geometries and audit records as potentially sensitive. The environment checker imports modules without opening study inputs or fitting models.
