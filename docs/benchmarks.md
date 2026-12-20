# Heat prediction benchmarks

[Overview](../README.md) · [Architecture](architecture.md) · [Environment](development.md) · [Ranking metrics](screening.md)

The benchmark package evaluates prediction quality and its consequences for site selection. The screening and placement studies accept caller-supplied observations and can run without fitting a model.

## Raster preparation

[geospatial.raster](../src/castor_model/geospatial/raster.py) reads local bands named with a common prefix, an underscore, the band key and a TIFF extension of `.tif`. Supply aligned `red`, `green`, `blue`, `nir08`, `lwir11` and `qa_pixel` bands and a separate elevation raster. Check the band transforms and projections before calling `audit_local_landsat_scene`. Use a metric coordinate system for aggregation.

The caller supplies `spec_data` with three groups.

| Group | Required keys |
| --- | --- |
| `target` | `scale`, `offset_k`, `plausible_min_c`, `plausible_max_c` |
| `qa` | `cloud_bit_positions`, `water_bit_position`, `min_valid_fraction_per_cell` |
| `grid` | `tabular_cell_m`, `spatial_block_m` |

The function returns a scene audit and aligned arrays. The aggregation factor rounds the requested cell width to a whole number of source pixels. Keep the resulting model cells distinct from the sampling grid. Use independent predictor support for analyses where knowledge of the target mask could influence features.

## Spatial evaluation

[baseline.evaluate_spatial_benchmark](../src/castor_model/benchmarks/baseline.py) expects a feature matrix with one row per unique cell, a temperature vector in degrees Celsius, projected coordinates in metres, cell IDs, feature names and a common area identifier. The split uses coordinates to assign blocks. Keep coordinates and thermal targets out of the learned feature matrix.

Set `run_lightgbm=False` for nearest-cell and ordinary least-squares comparisons. Enabling LightGBM requires `lgb_params`. The function refits each estimator within each training fold. [splits.py](../src/castor_model/evaluation/splits.py) balances whole blocks across folds. [leakage.py](../src/castor_model/evaluation/leakage.py) checks keys, feature names, disjoint groups and temporal order.

[tabular.partitions](../src/castor_model/benchmarks/tabular.py) supports rotating held-out folds and a buffered district holdout. Supply `fold` and flattened `block` vectors for the model rows. The `target` vector maps candidates to row indices, with negative entries marking absent support. District evaluation also needs a Boolean `eligible` mask and the correct number of block columns. The caller constructs the exclusion buffer. The function checks separation.

Pass the resulting iterator to `tabular.tabular` alongside `features`, `extra` and `observed` in the same input mapping. Supply seeds, a monotonic LightGBM settings mapping under `monotonic_lightgbm` including `early_stopping_rounds`, a list of feature constraint signs, context size, a local TabICL model path, ensemble size and device. Context sampling is without replacement. The training fold must contain enough rows. Validation labels determine tree stopping. Both context estimators receive the same sampled rows.

## Temporal evaluation

[history.py](../src/castor_model/benchmarks/history.py) represents aggregate thermal codes with integer ticks. Its conversion assumes five to nine valid source pixels per aggregate. Use `ticks(count, total)` on the valid count and summed thermal codes. For `prior`, supply a table with unique site-date pairs and columns `id`, `year`, `date`, `exact_c` and `ticks`. The preceding three years must be represented. Full-support dates require every site.

[panel.design](../src/castor_model/benchmarks/panel.py) takes a year per date, a date-by-site thermal array in ticks and a date-by-site-by-feature optical array. Build the design separately for each prediction year using only earlier thermal history. Stack the resulting rows in chronological order before calling `fit`. Supply observed labels for years preceding the test year. Both these labels and the `enhanced` feature must be daily site deviations in degrees Celsius, centred across the same candidate set. The blend uses the feature directly. The combined training and validation set must fit within the 4,096-row refit limit, counting each site on each date as a row. The immediately preceding year selects model settings and blend weights. The refit includes that validation year. Predictions are site deviations from the daily mean.

The panel settings mapping contains `rate`, `minimum_leaf`, `optical`, `weights`, `leaves`, `iterations`, `seeds`, `ensemble` and `outputs`. Include the `enhanced` optical feature. The ordered output names are `prior_mean`, `prior_median`, `last_year`, `optical`, `blend`, `boost_residual` and `tabicl_residual`. The separate `weights` argument points to the TabICL checkpoint. The settings key of that name holds candidate blend coefficients.

## Image models

| Module | Input and runtime contract |
| --- | --- |
| [encoder.py](../src/castor_model/benchmarks/encoder.py) | Six-channel image tiles of 48 by 48 pixels. Both initialization modes need a supplied `encoder.pos_embed` tensor of shape `(1, 785, 1024)`. Pretrained mode requires matching encoder parameters and the keys `encoder.temporal_embed_enc.scale` and `encoder.location_embed_enc.scale`. The loader verifies their presence and excludes them from the spatial computation. The ridge head selects a penalty using validation loss. Run the frozen feature and ridge computations under `torch.no_grad()` or detach their inputs before converting outputs to NumPy. |
| [unet.py](../src/castor_model/benchmarks/unet.py) | A compatible seven-band ResNet-50 state dictionary. The model retains blue, green, red and near-infrared channels. Supply local bands, a scene prefix, aligned row, column and block indices, observed targets and disjoint train, validation and test indices. Training uses CUDA. |

The U-Net tiler assumes three-by-three source pixel aggregation, 90 m cells and 1 km blocks. The largest retained row and smallest retained column define the origin. The largest retained column determines the block stride. Pixels outside those block columns receive a missing block ID. Supply block IDs consistent with that origin and stride. Supply `directory`, `scene`, `weights` and `unet_batch` in `cfg`. The training mapping `hp` requires `max_vram_fraction`, `backbone_lr`, `head_lr`, `weight_decay`, `epochs` and `patience`.

## Interpreting the metrics

Use [regression.py](../src/castor_model/evaluation/regression.py) for temperature errors and [metrics.score](../src/castor_model/evaluation/metrics.py) for paired, finite observation and prediction vectors with unique IDs. A positive bias means overprediction. Selection loss is the difference between the observed mean of the hottest available set and the observed mean of the predicted selection. The lower and upper overlap counts span possible resolutions of cutoff ties. Fractional overlap averages membership under independent uniform tie resolution. Report the comparison population and shortlist size with each statistic.
