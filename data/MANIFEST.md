# Empirical inputs

Verified 2026-12-31. Counts exclude the header. SHA-256 covers the complete file, including its header and line endings.

| File | Vintage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| [Orthodont.csv](Orthodont.csv) | Potthoff and Roy, 1964 publication | 108 | 5 | `57793f38654aefd74338be403738f75d469c979c5ed224a9025c9c7ae541b8ee` |
| [cms_hcris_fy2024_sth.csv](cms_hcris_fy2024_sth.csv) | FY 2024 staged extract | 2,977 | 18 | `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3` |

**VERIFIED**. The [nlme Orthodont documentation](https://stat.ethz.ch/R-manual/R-devel/library/nlme/html/Orthodont.html) identifies the cohort and units. The [Rdatasets CSV](https://vincentarelbundock.github.io/Rdatasets/csv/nlme/Orthodont.csv) was already in this repository as `benchmarks/Orthodont.csv` at `6f1b256`. The move preserves its bytes. The CSV adds a row index to the four data columns. There are 27 children with four measurements each, at ages 8, 10, 12 and 14 years. Distance is measured in mm.

**VERIFIED**. The hospital file is an unchanged copy of `/tmp/sota-data/cms_hcris_fy2024_sth.csv`. The upstream series is [CMS HCRIS Hospital Form 2552-2010](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports/hospital-2552-2010-form). Each provider code occurs once. In every row, `alos` equals `ip_days / discharges` in days per discharge. The binary `rural` field is used as supplied.

**COULD NOT CONFIRM**. The staging directory does not identify the CMS archive revision, worksheet mapping, rural coding rules or inclusion filters. FY 2024 comes from the supplied extract name. Its checksum identifies this subset only. No estimate is extrapolated to all US hospitals.

Resampling and masking happen in memory. The committed records contain neither imputed values nor bootstrap duplicates. The batch hashes in [results.json](../benchmarks/results.json) cover the native-endian float64 inputs passed to both compiled engines.
