# Spatial screening and ranking uncertainty

[Overview](../README.md) · [Architecture](architecture.md) · [Placement](placement.md)

## E1. Location sensitivity

Compare sampling methods on the same candidate population and observation dates. A shortlist can change near the cutoff even when the full rankings are strongly correlated. Report full-list agreement and the identities crossing the cutoff separately in your analysis.

### Sampling contract

1. Pass an unrotated geographic grid in EPSG 4326 and a sequence of mutable mappings containing `lon` and `lat` in degrees to [stop_geometry](../src/castor_model/geospatial/sampling.py). It adds a flattened `cell` index to each mapping. The returned array contains the point, cell centre and four corners in that order.
2. Call `locations(src, xy)` with a projected source raster whose horizontal units are metres. It transforms coordinates and computes the pixel intersections once per raster grid. Recompute when the projection, transform or extent changes.
3. Pass aligned single-band thermal and quality rasters to `scene_samples(thermal, quality, geometry, bits, tolerance)`. Supply the bit positions to exclude and a numerical tolerance for footprint coverage. Each site yields point, centre and area-weighted samples. Each sample contains a thermal digital number, valid area fraction and rejection reason string.
4. Match by date and site. Use a common validity mask for compared methods. Combine overlapping scenes on the same day before pooling across days. Account for partial coverage explicitly. Keep rejected observations missing.

[landsat.py](../src/castor_model/geospatial/landsat.py) converts Landsat Collection 2 Level-2 thermal digital numbers to degrees Celsius. Its `pool_cell_observations` function accepts records with `date`, `valid` and `lst_c`. Convert only once. The uncertainty summary below expects digital numbers.

For seasonal filtering, `wri_local_90day_window` uses an inclusive window extending 45 days on either side of the centre by default. This spans 91 calendar days on the reference calendar. The month-day set also includes February 29 when it contains both February 28 and March 1. Choose reference years independently of the dates reserved for evaluation.

### Comparing shortlists

Pass one-dimensional NumPy arrays of equal length. Use ascending, unique numeric IDs and finite floating-point scores. Higher values have higher priority. This function accepts the caller's aligned vectors.

```python
from castor_model.screening.ranking import comparison, overlaps

def compare_methods(ids, point, centre):
    agreement = comparison(point, centre)
    cutoffs = list(overlaps(ids, point, centre))
    return agreement, cutoffs
```

[ranking.py](../src/castor_model/screening/ranking.py) assigns average ranks to tied scores for Spearman correlation. Stable input order resolves ties for deterministic membership. A constant vector has undefined correlation. The overlap generator covers every nontrivial shortlist size from one through the population size minus one. Each row gives membership changes and the ties crossing the boundary.

## E2. Ranking uncertainty

The [resampling module](../src/castor_model/screening/uncertainty.py) samples whole dates with replacement within each year and month. A common draw applies across all candidates and methods, preserving their dependence. Choose the target season before calling the module.

| Argument | Contract |
| --- | --- |
| `dates` | Unique ISO calendar date strings aligned with the first axis |
| `cube` | Floating-point thermal digital numbers with axes `date × site × method`. Use NaN for missing support. Each site and method needs a finite baseline median. |
| `ids`, `methods` | Ascending numeric NumPy ID array and distinct method names aligned with the last two axes |
| `cfg` | Mapping with a nonnegative integer `seed`, positive integer `draws` and `percentiles` set to the fifth, fiftieth and ninety-fifth percentiles for the named output fields |

```python
from castor_model.screening import uncertainty
from castor_model.screening.ranking import ranks

def inclusion_by_method(dates, cube, methods, cfg):
    draws = uncertainty.indices(dates, cfg)
    samples, complete, missing = uncertainty.resample(cube, draws)
    if not complete.any():
        raise ValueError("No complete paired draw")
    probabilities = {}
    for index, name in enumerate(methods):
        _, low, high, _ = ranks(samples[:, index])
        probabilities[name] = uncertainty.fractional(low, high)
    return probabilities, complete, missing
```

The sample axes are `accepted draw × method × site`. The Boolean `complete` vector covers every attempted draw. The `missing` matrix flags a site with a missing method median for an attempted draw. If one site lacks a method, the entire draw drops from the paired comparison. Report the accepted denominator. Inclusion frequencies are conditional on that support rule.

Each probability matrix has one row per site. Column `k - 1` gives membership credit for a shortlist of size `k`. Fractional credit divides the remaining places evenly across a cutoff tie. Across sites the column sums to `k`.

For detailed output, `stress` omits individual years, calendar months and dates. It appends diagnostics to caller-owned lists and returns the omitted-year ranks. Pass those ranks to `summarize` with a history name, the aligned inputs, a later-rank mapping, the set of later observed IDs and empty `rows` and `counts` lists. Use the populated lists for all methods. The two frequency arrays returned alongside the summary describe only the last method. Keep any later observations out of the resampling cube.

Resampling describes ranking stability under the available dates. Systematic cloud cover, persistent mapping errors and unobserved passenger demand require separate checks.
