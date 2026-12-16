# Data sources and attribution

The two included files are redistributed unchanged under the
[Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
Retain the attribution and license link and indicate any further changes.
The license applies to these files, not to ICAP data. No endorsement is implied.

## `market_panel_daily.csv` — included

Fengyi Zhang (2026), *Paper-05 China carbon market daily panel (CEA + eight
pilots) — connectedness replication data*. OSF, frozen panel v1.20-frozen.
[Project](https://osf.io/7b2gz/) · [DOI: 10.17605/OSF.IO/7B2GZ](https://doi.org/10.17605/OSF.IO/7B2GZ)
· [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

SHA-256: `9a28dc3aa16d2af23e392a601ecb64504d070bed9c375313c058e06a39668067`

No file changes. Only this published panel is included, not upstream source
files. At runtime, the eight pilots use weekday average prices from
2021-01-04 onward with positive volume and price. A positive closing quote
is used only to reject averages deviating by more than 30%.

## `碳价格与配额.xlsx` — included

Xiao, Min; sun, zhen chen; Zhang, Diao; Liu, Mingyue; Zhao, Yingxiu; Liu, Yu
(23 February 2026), *Datasets for Carbon Pricing and Energy Markets in
Sustainable Production (2003-2025)*. Mendeley Data, V1.
[Dataset](https://data.mendeley.com/datasets/d4bv52fgmd/1) ·
[DOI: 10.17632/d4bv52fgmd.1](https://doi.org/10.17632/d4bv52fgmd.1)
· [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

SHA-256: `41592d944375b3109010c151d9b1c103fb906d608afcbfd529d7381f18896697`

Extracted from the original archive without modifying the workbook. Only
distinct weekday dates with a numeric Shanghai quote are used to filter
historical ICAP dates before the exchange-panel switch.

## `icap_systems.json` — required, not included

International Carbon Action Partnership (ICAP), [Allowance Price Explorer](https://allowancepriceexplorer.icapcarbonaction.com/),
[systems endpoint](https://allowancepriceexplorer.icapcarbonaction.com/api/systems).
Reference retrieval: 2026-10-30.

Reference SHA-256: `8ac6386929b776ffe6c286ed1308f7f36af00d2ab0068cd5a250d55a090d1c7d`

Review [ICAP's terms](https://icapcarbonaction.com/en/terms-use-and-documentation-notes-allowance-price-explorer) and obtain the file independently if permitted. Save the
JSON response as `data/icap_systems.json` relative to the repository root,
or keep it outside the repository and pass `--icap "$HOME/icap_systems.json"`
to the runner, substituting your authorized file's location.
Do not redistribute it with this repository. The live endpoint may change;
compare the original bytes before running. The reader expects an array of
systems with numeric `id` and date-indexed `values.secondary` arrays
containing USD, EUR and local currency in that order.

Only positive local-currency weekday prices are used. Shenzhen starts at the
exchange-panel switch. Shanghai uses the workbook date filter; the other
historical series and CEA drop consecutive unchanged prices. CEA uses ICAP
throughout. After joining sources, the code removes sharp reversals in up
to two passes and excludes returns spanning over 14 calendar days.

To check all three files on Linux, run from the repository root:

```bash
sha256sum data/market_panel_daily.csv data/碳价格与配额.xlsx data/icap_systems.json
```
