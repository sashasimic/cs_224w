# Heatwave forecasting

This branch archives the observed-price study and the saved day-ahead forecast ablation. The [forecast result](../results/c3_gat_heatwave_persistence.json) contains the run configuration, dataset versions, matched scores, control runs and source checksums. The [observational result](../results/heatwave_observed_associations.json) records the price and wind associations and their intervals.

## What we tested

A local heatwave is at least three consecutive days above a bidding zone’s seasonal 90th percentile for daily maximum temperature, using a fixed 2010–2020 reference. Heatwave evenings are the five delivery hours starting from 17:00 through 21:00 in Europe/Brussels.

The forecast experiment used seed 0 and the same graph, update schedule and evaluation hours across all three runs. The forecast variants masked temperature, used the day-ahead temperature forecast, or added forecast temperature excess and heat persistence over the previous two days. Each variant kept wind and solar inputs.

## Saved results

| Temperature inputs | Validation heatwave-evening MAE | Test heatwave-evening MAE | Test all-hours MAE |
|---|---:|---:|---:|
| Temperature masked | 40.93 | 24.57 | 16.07 |
| Day-ahead temperature | 40.89 | 24.79 | 16.06 |
| Day-ahead temperature + short heat features | **40.26** | **24.33** | **15.98** |

MAE is in EUR/MWh. The validation period was 1 April 2024–31 March 2025 and contains 4,180 matched heatwave-evening zone-hours. The test period was 1 April 2025–30 September 2026 and contains 8,075 matched heatwave-evening zone-hours and 565,320 all-hours observations. The test heatwave-evening MAE change from adding the two features was −0.46 EUR/MWh, with a paired 95% interval of −1.07 to +0.14. Signed error, measured as forecast minus observed price, moved from −11.33 to −7.91 EUR/MWh.

Across May–September 2022–2026, observed heatwave evenings were associated with prices 26.14 EUR/MWh higher after accounting for zone-by-year-month and weekday effects. The 95% interval was 18.02 to 34.25 EUR/MWh.

The original forecast runs used a cutoff-audit checkout and its pinned weather inputs. The [interactive heatwave report](https://cs224w-project.ashebzukhov.com/heat-experiments.html) has the maps, replay and further comparisons.
