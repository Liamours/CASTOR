# Exposure, shade and site verification

[Overview](../README.md) · [Screening](screening.md) · [Architecture](architecture.md)

## E3. Passenger exposure

[exposure.py](../src/castor_model/placement/exposure.py) estimates unshaded passenger-minutes from repeated counts. Each count represents the interval it covers. Record missed intervals so that a gap remains distinguishable from an observed empty stop.

| Scan fields | Meaning |
| --- | --- |
| `minutes`, `visible`, `interrupted` | Positive interval duration and two Boolean observation flags |
| `sun`, `shade`, `uncertain` | Nonnegative waiting counts for each usable interval |
| `positions`, `weather`, `assessable` | Shaded capacity, observation conditions and eligibility for a capacity assessment |
| `date`, `start` | Shared time keys required for comparisons across sites |

Call `exposure(scans)` with a list of intervals. The lower bound sums direct-sun counts multiplied by minutes. The upper bound also counts uncertain passengers. Rates multiply the totals by sixty and divide by observed minutes. They describe passenger-minutes per observed hour. No usable time yields missing estimates. The counts do not identify unique riders.

Use `shared_rates(library)` with a mapping from site ID to scans. It keeps usable intervals matched by date, start and duration across every site. Separate service and weather conditions before matching. For `review(scans, service, tree, trellis)`, provide explicit weather, assessability and capacity. Missing weather defaults to clear and missing assessability defaults to true. Use `unknown` for unresolved feasibility evidence.

## E4. Shade geometry

[shade.evaluate(site)](../src/castor_model/placement/shade.py) projects horizontal outlines along the solar direction and clips their union to the waiting polygon. Use one local coordinate system in metres with east on the horizontal axis and north on the vertical axis.

| Site field | Required representation |
| --- | --- |
| `id`, `source`, `role` | Caller-defined keys for provenance and evaluation role |
| `lat`, `lon` | Geographic coordinates in degrees for solar position |
| `waiting`, `traced` | Valid Shapely waiting polygon and one independently traced shade geometry per timestamp |
| `times`, `hours` | Unique timezone-aware daylight timestamps and positive duration weights in hours |
| `objects` | Existing outlines with `shape`, `height` in metres and `kind`. Set `solid` for an extrusion to ground. The static reference uses objects of kind `roof`. |
| `options`, `stages` | Map intervention names to alternative outlines with height and transmission between zero and one. Map each stage to its intervention names. Reserve `existing` and `static_roof` for the built-in comparisons. |

The function returns interval rows and a site summary. Area is in square metres. Duration-weighted area is in square metre-hours. Transmission scales the additional area-hours, leaving geometric coverage unchanged. Objects with interior holes require decomposition before solid extrusion.

Use `compare(summaries)` to compare the projection with the static roof reference at sites with observed shade. It checks mean absolute area-share error in percentage points and intersection over union. A scenario must exceed the projection error across its variants to qualify. This is a geometric screening rule. Temperature effects require separate observations.

## E5. Verification policy

[replay.py](../src/castor_model/placement/replay.py) simulates one crew moving through a finite set of evidence requests. Each policy receives the same initial information and constraints. A site qualifies when service, demand, shade deficit and space all pass. A failed fact excludes it. An unresolved fact keeps it provisional unless another fact has failed.

### Evidence contract

- **Sites** map numeric IDs to records containing `site`, `direction`, `heat`, `facts` and optional `rates`. Use a unique boarding point and direction per record. The fact keys are `service`, `demand`, `shade` and `space`. Values are `pass`, `fail` or `unknown`.
- **Actions** identify a site with `id`, a unique `slot`, an `action` name and the `facts` it can reveal. Supply `minutes` for flexible work. Booked work uses `start` and `end` in minutes on the crew clock, plus `date`, `direction` and `location`. Optional `requires` lists facts that must already pass.
- **Movement** uses a mapping from ordered location pairs to nonnegative travel minutes. Include self-transitions and both directions to `origin`. Use positive staff-minute budgets, a positive crew size and a positive integer selection capacity. Setup uses staff-minutes. Travel and waiting use elapsed minutes.
- **Evidence** is provided by `buy(slot)` only after a request. Return an `evidence` identifier and the revealed `facts`, with optional `actual` duration in elapsed minutes, `failed` flag and `scans`. Booked scans must cover the entire interval consecutively, including missed segments. Supply site, direction, date, start and end as required by `validate_booking`. Scan times use zero-padded hours and minutes.

Use a single service day per replay. Booking boundaries and the crew start time are minutes since midnight. Dates validate the returned scans. They do not advance the clock to another day. Keep the entire schedule within the same day.

The trace reports travel, waiting and cost in staff-minutes. The start and finish clocks use elapsed minutes. A new scan purchase replaces the previous scan set for that site when the policy recomputes shared rates. Design each booking to contain the full comparison window it should represent.

### Policy comparison

Sites with missing heat sort last in every priority order, even when exposure and demand are complete. Within each heat-availability group, exposure takes precedence when comparable rates exist for every site. Demand and heat break ties in that order. The heat policy bypasses passenger rates. The cost and CASTOR policies can choose a cheaper action ahead of the first site in that order.

| Policy | Choice among feasible actions |
| --- | --- |
| `heat` | Process higher thermal priorities first. |
| `conventional` | Use the initial exposure order with demand and heat as fallbacks. |
| `routine` | Follow the current priority and standard fact order. Reorder when comparable scans become available. |
| `cost` | Choose the smallest immediate staff-time cost, including travel and waiting. |
| `castor` | Test whether alternative fact outcomes change provisional membership. Choose the least costly relevant request. Fall back to routine order if none changes membership. |

A feasible action must leave a possible route to complete that site and return within budget. An overrun consumes time and withholds the late evidence. CASTOR evaluates possible outcomes, without estimating their probabilities.

```python
from castor_model.placement import replay

def select_sites(sites, actions, make_reader, travel, budget, cap):
    return {
        policy: replay.replay(policy, sites, actions, make_reader(), travel, budget, cap)
        for policy in replay.POLICIES
    }
```

Give each policy a fresh reader over the same concealed evidence. Keep the reference assessment separate. Once all selections are locked, call `score(run, labels, cap, rates)` with independent site labels and burden rates. Unknown labels remain unresolved. The `paired` function bounds the difference in confirmed counts under unresolved labels. These bounds express missing evidence, without a statistical confidence level. Use `superiority` only with all policies present and independently obtained reference labels.
