# GABK

Train one GABK model (`gabk-p`) and evaluate its calibrated 90% prediction
bands for the next observed log return. The only price convention is VWAP.
The market order is Shanghai, Beijing, Shenzhen, Tianjin, Chongqing, Fujian,
Guangdong, Hubei and the national market (SH, BJ, SZ, TJ, CQ, FJ, GD, HB, CEA).

## Run

Use Python 3.12 and run the following from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_gabk.py --help
```

**Before training**, obtain the ICAP Allowance Price Explorer systems JSON
yourself under ICAP's terms. Pass its location with `--icap` or save it
at the default repository location `data/icap_systems.json`.
It is not redistributed or downloaded by this code. See [data provenance,
licenses and SHA-256 checksums](data/README.md) for the required format and
reference version. The two bundled inputs are unmodified CC BY 4.0 files
from Fengyi Zhang (OSF) and Min Xiao et al. (Mendeley Data).

```bash
python scripts/run_gabk.py --seed 0 --icap "$HOME/icap_systems.json"
```

Omit `--icap` to use the default file. Relative arguments are resolved
from the working directory. A missing file, malformed JSON or invalid
market data stops the run with a diagnostic before training.

The CPU run writes to `outputs/seed_0/` by default. Repeating a seed replaces
its files. The output directory is ignored by Git.

* `predictions.csv.gz`: observations, issue and reveal dates, features and
  raw model outputs (`mu` and `lq`, the normalized center and log half-width).
  Predictions are blank for observations issued before January 2017.
* `metrics.csv`: one row for the run. `pin` uses all eligible predictions;
  `gap_dev` and `mkt_gap_dev` average absolute deviations from 10% misses
  across gaps and market-gap cells respectively (at least 20 observations
  per cell for the latter). `roll60` averages each market's lowest rolling
  60-observation coverage. `wink` is the mean interval score. The `_long`
  suffix restricts pinball loss, width or interval score to gaps over one
  open day.
  `forget_long` (F_L) averages the final long-gap pinball loss minus
  the lowest loss observed since the later of 2017 and the cohort year,
  for reveal-year cohorts 2014–2025. `bwt_all` (B) averages final minus
  own-year-end pinball loss over all gaps for cohorts 2017–2025.
* `groups.csv`: count and miss rate for each observed market-gap cell after
  calibration warm-up. Gap codes 0–3 mean 1, 2, 3–5 and more than 5 open days.

## Protocol

The GRU uses up to 20 past observations. Pretraining uses returns revealed
before 2017 (30 epochs). From January 2017 through September 2026, each
month's issues use the network before that month's updates. The realized
gap selects the band at evaluation. At month end, 20 Adam steps each sample
up to 32 newly revealed and 32 remembered examples. A gap-balanced reservoir
holds up to 2,000 rows. The retention loss matches stored log half-widths
at 1, 2, 3, 5 and 8 open days without shifting the stored targets.

After the December updates in 2017–2025 and the final September 2026
update, the model scores each 2014–2026 reveal-year cohort on all gaps
and on long gaps separately. These diagnostics stay in memory and do
not affect training. Calibration runs only during evaluation.

Evaluation reads the saved predictions and calibrates each market separately.
It initializes the log multiplier from the first 250 normalized errors,
then processes all rows in reveal order, computing each interval before
updating the market, gap and trading-frequency offsets. The first 250 rows
per market are excluded from calibrated metrics, not from pinball loss.
The reference inputs give 9,206 post-warm-up observations, including 1,272
long gaps. A different ICAP export can change the panel or exceed the fixed
calendar and prediction window. The historical spike filter uses the next
observation, so this is a retrospective data-cleaning protocol.
