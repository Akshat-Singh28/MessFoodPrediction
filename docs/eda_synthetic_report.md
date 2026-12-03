# Exploratory Data Analysis: Synthetic Mess Food Dataset

> **Synthetic development data only.** These summaries describe generated sample records, not measured university operations and not real-world predictive performance.

## Dataset overview

- Dimensions: **1,460 rows × 15 columns**
- Columns: `date`, `meal_period`, `menu_category`, `expected_students`, `actual_students`, `exam_day`, `holiday`, `special_event`, `temperature_c`, `rainfall_mm`, `prepared_kg`, `consumed_kg`, `edible_leftover_kg`, `discarded_waste_kg`, `dataset_type`
- Date range: **2025-01-01 to 2025-12-31** (365 distinct dates)

## Records and data quality

### Records per meal

| Meal | Records |
|---|---:|
| Breakfast | 365 |
| Dinner | 365 |
| Lunch | 365 |
| Snacks | 365 |

- Missing cells: **0**
- Exact duplicate records: **0**
- Validator status: **VALID**

## Numerical summary statistics

Values are shown in the source units; student counts are people, temperatures °C, rainfall mm, and food quantities kg.

| Column | Count | Mean | Std. dev. | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| `expected_students` | 1,460 | 472.301 | 195.039 | 44.000 | 446.500 | 988.000 |
| `actual_students` | 1,460 | 469.264 | 193.765 | 45.000 | 444.000 | 987.000 |
| `temperature_c` | 1,460 | 26.473 | 5.437 | 17.000 | 26.300 | 36.000 |
| `rainfall_mm` | 1,460 | 3.730 | 6.836 | 0.000 | 0.000 | 24.000 |
| `prepared_kg` | 1,460 | 212.218 | 130.458 | 11.587 | 190.639 | 609.267 |
| `consumed_kg` | 1,460 | 187.466 | 114.933 | 10.043 | 167.559 | 527.973 |
| `edible_leftover_kg` | 1,460 | 15.305 | 11.317 | 0.441 | 12.221 | 63.356 |
| `discarded_waste_kg` | 1,460 | 9.447 | 7.234 | 0.298 | 7.347 | 48.131 |

## Rainfall distribution and IQR review flags

Zero rainfall: **1,028/1,460** records; positive rainfall: **432** records.
The overall 1.5×IQR upper fence is **12.00 mm** and flags **228** records. These are review flags, not automatic errors.
Because this synthetic distribution has many zero-rain records, the overall fence is applied to a zero-inflated mixture. The positive-rain quantiles below help inspect rainfall amounts conditional on rain being present.

| Positive-rain quantile | mm |
|---|---:|
| Min | 0.300 |
| 25% | 6.988 |
| 50% | 12.200 |
| 75% | 18.125 |
| 90% | 22.680 |
| 95% | 23.500 |
| 99% | 23.900 |
| Max | 24.000 |

## Food totals

Waste percentage is defined here as **total discarded_waste_kg ÷ total prepared_kg × 100**. Edible leftovers remain a separate category and are not included in discarded waste.

| Quantity | Total (kg) |
|---|---:|
| Prepared | 309,838.918 |
| Consumed | 273,701.038 |
| Edible leftovers | 22,345.158 |
| Discarded waste | 13,792.722 |
| Discarded waste / prepared | 4.45% |

## Average consumption and discarded waste by meal

| Meal | Records | Mean consumed (kg/record) | Mean discarded (kg/record) |
|---|---:|---:|---:|
| Breakfast | 365 | 129.857 | 6.454 |
| Dinner | 365 | 247.215 | 12.817 |
| Lunch | 365 | 307.747 | 15.222 |
| Snacks | 365 | 65.047 | 3.294 |

## Interpretation and limitations

The dataset is programmatically generated with a fixed seed. Its totals and averages describe only the generator's assumptions. They must not be presented as actual mess measurements or as evidence of model accuracy. Synthetic weather values are illustrative, not observed forecasts or records.
