# Results — release 0.1.0

Released 2026-12-18. Built by `python/prepare_release.py` from the model's `output/` folder; do not edit by hand. Methods: `methodology/`; changes and known issues: `CHANGELOG.md`.

## Headline results

Population accuracy in the back-tests (mean absolute percent error across counties):

| Back-test | Design | Counties | Model | No change | Best simple benchmark |
| --- | --- | --- | --- | --- | --- |
| A10 | Launch April 1, 2010 (Census 2010); scored against Census 2020 counts. | 3,122 | 6.76% | 6.84% | 6.80% (linear trend) |
| A5 | Launch July 1, 2010; 5-year population test against intercensal July 2015 (calibrates 5-year intervals). | 3,123 | 3.84% | 3.60% | 3.60% (no change) |
| B5 | Launch July 1, 2020; scored against Vintage 2025 July 1, 2025 estimates. Held out: run after the methodology is frozen. | 3,135 | 3.19% | 3.79% | 2.77% (average of linear, exponential and share-of-state) |

The 80% prediction intervals calibrated on back-test A5 contained 59% of the outcomes in back-test B5. The production intervals were recalibrated; `prediction_intervals.csv` shows the back-tests each set rests on.

Forecast, base scenario: by 2035, 1,377 of the 3,132 counties with a gap estimate, holding 44% of the 2025 population, are short of their housing requirement by a combined 3.9 million units if building continues at its recent pace. Across the low and high scenarios the combined shortfall is 0.7 to 11.6 million units. Summed over all counties the base-scenario gap is a net surplus of 2.1 million units, but a surplus in one county cannot house a shortfall in another; `national_totals.csv` has every scenario and year.

## Files

| File | What it holds |
| --- | --- |
| `county_forecasts.zip` | Every county × scenario (low, base, high) × horizon (0, 5, 10 years) × measure. Columns: run, geoid, date, horizon, scenario, measure, value, epi_low, epi_high. Zipped; holds county_forecasts.csv. |
| `county_population_by_age_sex.zip` | Projected population by age group and sex for every county, scenario and horizon. Zipped; holds county_population_by_age_sex.csv. |
| `county_parameters.csv` | Every estimated county parameter, raw and after shrinkage: migration, fertility, headship, realization factor, available share. |
| `county_sensitivity.csv` | How much each assumption, changed one at a time, moves each county's 10-year gap. |
| `demo_counties.csv` | The demonstration counties: every measure, with the low, base and high scenarios side by side. |
| `national_totals.csv` | Sums over all counties by scenario and year, with the number of counties that have a gap estimate, the number short of their requirement, their combined shortfall and their share of the launch-year population. |
| `backtest_accuracy.csv` | Accuracy of the model and each benchmark by back-test and measure: MAE, RMSE, MAPE, median APE, bias (MALPE) and share of counties within 5%. |
| `backtest_accuracy_by_group.csv` | The same metrics by county size class and growth class, for each back-test. |
| `backtest_county_errors.zip` | Every county's forecast, actual value and percent error, for each back-test, measure and method. Zipped; holds backtest_county_errors.csv. |
| `backtest_model_vs_benchmarks.csv` | Share of counties in which the model was closer to the actual value than each benchmark. |
| `prediction_intervals.csv` | Empirical 80% interval bounds (10th and 90th percentiles of percent error) by size class, with the back-tests each set was calibrated on. |
| `prediction_interval_coverage.csv` | How often the 5-year intervals contained the outcome in the held-out back-test. |
| `backtest_employment_model_B5.csv` | The employment add-on's regression as fitted for back-test B5 (not used in production). |
| `skipped_counties.csv` | Counties skipped in each run, and why. |
| `run_manifests/production.json` | Settings, code version and input checksums for the production run. |
| `run_manifests/testA10.json` | Settings, code version and input checksums for the testA10 run. |
| `run_manifests/testA5.json` | Settings, code version and input checksums for the testA5 run. |
| `run_manifests/testB5.json` | Settings, code version and input checksums for the testB5 run. |
| `SHA256SUMS.txt` | SHA-256 checksum of every file above. |

## Definitions

- **Geography.** 3,135 counties. Excluded: Connecticut (its county geography changed in 2022) and Puerto Rico.
- **Horizons.** `horizon` 0, 5 and 10 are July 1 of 2025, 2030 and 2035.
- **Scenarios.** Each combines four assumptions — low: migration low, headship low, vacancy low, supply high; base: migration base, headship base, vacancy base, supply base; high: migration high, headship high, vacancy high, supply low.
- **Housing requirement.** `required_units` = owner households / (1 − owner vacancy allowance) + renter households / (1 − renter vacancy allowance). Allowances, low / base / high: owners 1.5% / 2.0% / 2.5%; renters 5.0% / 6.0% / 8.0%.
- **Available units.** `available_units` = housing stock × the county's available share, which leaves out vacant units that are seasonal, held for migrant workers or otherwise off the market (Census "other vacant").
- **Gap.** `gap` = `required_units` − `available_units`: positive is a shortfall, negative a surplus. `existing_gap` is the gap in the launch year, `growth_in_need` the change in `required_units` since then, and `pipeline` the expected net additions since then: the county's realization factor (kept between -1 and 3) × its average annual permits in 2023–2025 × years (a county with no permit data follows its 2010–2020 census trend). So `gap` = `existing_gap` + `growth_in_need` − `pipeline`.
- **Income bands.** Households by HUD Area Median Family Income band: `le30` (30% or less), `30_50`, `50_80`, `80_100` and `gt100` (over 100%); `hh_gt80` = `80_100` + `gt100`. Band shares come from HUD CHAS.
- **Prediction intervals.** `epi_low` and `epi_high` are 80% empirical intervals: the 10th and 90th percentiles of past percent errors by county size class, applied to the base forecast. They are given for population at 5 and 10 years and households at 10 years.
- **Accuracy.** Percent error = (forecast − actual) / actual × 100. MAPE is its mean absolute value; MALPE its mean, so a positive bias means over-projection.
- **Benchmarks.** `CONST` no change; `LIN` linear trend; `EXP` exponential trend, 10-year base; `EXP_RECENT` exponential trend, 5-year base; `SHR` constant share of state; `AVE` average of linear, exponential and share-of-state.

## Read before using

- The requirement counts households that exist, plus a vacancy allowance. It does not count households that have not formed because housing is scarce or costly, so it likely understates shortfalls in tight markets.
- Expected additions assume each county's recent permit pace continues, with no feedback from prices or costs.
- Known issues for this release are listed in `CHANGELOG.md`.
- Whitman County, WA (53075) was moved from the demonstration set to a stress test after the production run (see `CHANGELOG.md`); its results are in `county_forecasts.zip` like every other county's.
- 4 counties have blank cells for some measures, listed below. National totals leave the blanks out.

| County | FIPS | Blank measures | Why |
| --- | --- | --- | --- |
| Chugach Census Area, AK | 02063 | `available_units`, `gap`, `pipeline` and `stock` | created in 2019, so there is no 2010 housing count for the supply trend |
| Copper River Census Area, AK | 02066 | `available_units`, `gap`, `pipeline` and `stock` | created in 2019, so there is no 2010 housing count for the supply trend |
| Kalawao County, HI | 15005 | `hh_*`, `owner_*` and `required_units_*` by income band | HUD CHAS reports no owner households, so owners cannot be split by income |
| Benson County, ND | 38005 | `available_units`, `existing_gap`, `gap` and `stock` | its 2020–2025 housing-unit estimates were skipped when the Census Bureau's file was read: that file marks every county row with a leading period except Benson's |

## Demonstration counties

| FIPS | County | State | Why it is included |
| --- | --- | --- | --- |
| 55025 | Dane County | Wisconsin | Large, growing university county (familiar data; outside the SEWRPC region) |
| 55125 | Vilas County | Wisconsin | Small, seasonal-home county: tests the seasonal/other-vacant adjustment |
| 04013 | Maricopa County | Arizona | Very large, fast-growing metro core |
| 04019 | Pima County | Arizona | Large metro, slower growth, university |
| 04025 | Yavapai County | Arizona | Medium retirement-destination county; old age structure |
| 26163 | Wayne County | Michigan | Very large county with long-run population and housing loss |
| 26081 | Kent County | Michigan | Large, steadily growing metro county |
| 26103 | Marquette County | Michigan | Small, stable Upper Peninsula county with a university |
| 37183 | Wake County | North Carolina | Large, very fast-growing metro county |
| 37119 | Mecklenburg County | North Carolina | Large metro core with strong in-migration |
| 37083 | Halifax County | North Carolina | Small, declining rural county |
| 48201 | Harris County | Texas | Very large, diverse metro core with heavy international migration |
| 48453 | Travis County | Texas | Large, fast-growing metro core |
| 48209 | Hays County | Texas | Medium, very fast-growing exurban county |
| 53063 | Spokane County | Washington | Large regional metro outside a major coastal market |
| 53065 | Stevens County | Washington | Small, rural, slow-growing county without a university |

## Reproduce

```bash
python python/run_acquire.py
python python/run_prepare.py
python python/run_backtest.py --tests testA10 testA5
python python/run_backtest.py --tests testB5
python python/run_forecast.py
python python/prepare_release.py
```

The SHA-256 checksum of every input is recorded in `run_manifests/`; the results match only if the downloaded source files match.
