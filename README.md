# Quantity-Discount-Aware Order Optimization

**Group 7 · Special Topics in Software Engineering · Maltepe University**
Instructor: Asst. Prof. Dr. Önder Tombuş

Team: Yavuz Yaman (220706042), Emre Koç (220706047), Deniz Sarıgül (220706027),
Muhammed Mirza Bekiroğlu (220706022), Muzaffer Demirhan (230706004),
Sümeyra Durdağı Bilgili (220706901)

Repository: https://github.com/Jaimex-3/Group7-Quantity-Discount-Aware-Order-Optimization

## About the project

Suppliers often give a lower unit price for larger orders. Ordering too
little misses the discount; ordering too much ties up cash and storage, and
stock may expire. This project builds a Python service that recommends the
order quantity with the lowest total annual cost (purchase + ordering +
holding) under all-units and incremental quantity discounts, subject to
storage capacity, budget and shelf-life limits. The service reads vendor
price lines and sales from Odoo 17 and writes a draft request for quotation
(RFQ) that a buyer approves in Odoo. Four ordering policies are compared in a
daily simulation on demand calibrated on the Online Retail II data set and on
its held-out last six months.

## Status

| Objective | Status |
|---|---|
| O1 All-units and incremental discount optimization | Done; verified against brute force (300 cases) and a PuLP MILP (50 cases) |
| O2 Capacity, budget and shelf-life constraints | Done |
| O3 Odoo integration (draft RFQs, human approval) | Done; Odoo 17.0 in Docker, end-to-end scenarios in `03_Code/outputs/logs/odoo_e2e.log` |
| O4 Scenario generator calibrated on real data (Online Retail II) | Done; 40 products, fidelity within tolerance for 39 of 40 |
| O5 Simulation comparison of four ordering policies | Done; 640 calibrated scenarios, held-out check, sensitivity analysis |

## Package contents

```
├── README.md                    this file
├── 01_Documents/
│   ├── ..._Final_Project_Document.docx / .pdf   project document and final report (plan, literature, results)
│   └── Progress_Note.docx / .pdf                status at the progress submission (historical)
├── 02_Presentation/                             presentation (.pptx / .pdf)
└── 03_Code/
    ├── requirements.txt, pytest.ini, .coveragerc
    ├── qdopt/                   the Python package
    │   ├── schedule.py          price tiers; all-units and incremental purchase cost
    │   ├── optimizer.py         optimize(), brute_force(), eoq(), total_cost()
    │   ├── milp.py              PuLP MILP cross-check of optimize()
    │   ├── data.py              Online Retail II cleaning, daily series, split, Syntetos classes
    │   ├── generator.py         calibrated demand generator and fidelity check
    │   ├── demand.py            synthetic daily demand (first, preliminary comparison)
    │   ├── scenarios.py         random prices, costs and constraints per scenario
    │   ├── simulation.py        policies A-D, daily inventory simulation
    │   ├── experiment.py        batch runs, paired comparison, 95 % CIs
    │   ├── sensitivity.py       one-factor-at-a-time sensitivity analysis
    │   ├── odoo_client.py       Odoo XML-RPC client, recommendation, draft RFQ
    │   └── report.py            figures
    ├── scripts/                 command-line entry points (see below)
    ├── config/                  incremental_tiers.json, odoo.example.json
    ├── odoo/docker-compose.yml  Odoo 17.0 Community + PostgreSQL 16
    ├── data/processed/          cleaned series of the 40 selected products (raw data not included)
    ├── tests/                   pytest suite
    └── outputs/                 tables (CSV), figures (PNG), logs, Odoo screenshots
```

## Installation

Python 3.10 or newer (tested with 3.14 on Windows 11).

```bash
cd 03_Code
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest                  # all tests; the live Odoo tests are skipped unless ODOO_URL is set
coverage run -m pytest && coverage report
```

## Commands

All commands run from the `03_Code` folder.

**1. Worked example and synthetic comparison** (no data needed)

```bash
python scripts/worked_example.py                  # Q = 500, TC = 11,370.00
python scripts/run_simulation.py                  # 500 synthetic scenarios, seed 2026
python scripts/run_simulation.py --cover-days 60  # sensitivity of policy A's cover
```

**2. Data** — download *Online Retail II* from the UCI Machine Learning
Repository (data set no. 502, https://doi.org/10.24432/C5CG6D, CC BY 4.0),
unzip it and put `online_retail_II.xlsx` (about 45 MB, two sheets) in
`03_Code/data/raw/`. The raw file is not part of the package. The processed
files in `data/processed/` are included, so steps 3-5 also work without it.

```bash
python scripts/prepare_data.py       # about 2 minutes; writes data/processed/ and outputs/logs/prepare_data.log
```

**3. Generator fidelity**

```bash
python scripts/check_generator.py    # outputs/tables/generator_fidelity.csv, fig4
```

**4. Calibrated comparison, held-out check, sensitivity, MILP**

```bash
python scripts/run_simulation.py --demand calibrated            # 640 scenarios -> calibrated_*.csv, fig5-fig7
python scripts/run_simulation.py --demand calibrated --holdout  # real Jun-Dec 2011 demand; runs once
python scripts/run_sensitivity.py                               # about 10 minutes -> sensitivity.csv, fig11
python -m pytest tests/test_pulp_crosscheck.py                  # PuLP cross-check
```

The held-out run refuses to overwrite `outputs/tables/holdout_results.csv`
(the held-out period is used only once); `--force-holdout` overrides this.

**5. Odoo** (Docker Desktop)

```bash
cd odoo && docker compose up -d && cd ..   # Odoo 17.0 + PostgreSQL 16 on http://127.0.0.1:8069
python scripts/odoo_setup.py               # database "qdopt", Purchase/Inventory/Sales, field check
python scripts/odoo_seed.py                # vendor, demo products, price lines, sales history (re-runnable)
python scripts/recommend_order.py --product QD-DEMO --dry-run
python scripts/recommend_order.py --product QD-DEMO                     # draft RFQ, 500 units at 9.00
python scripts/recommend_order.py --product QD-DEMO --shelf-life-days 90
python scripts/recommend_order.py --product QD-DEMO --budget 4000
python scripts/recommend_order.py --product QD-DEMO --discount-type incremental
$env:ODOO_URL = "http://127.0.0.1:8069"; python -m pytest -m odoo        # live tests (PowerShell)
```

`odoo_setup.py` writes the admin login of the local test database to
`config/odoo.local.json`, which is git-ignored and not in the package.
Settings can also come from the environment variables `ODOO_URL`, `ODOO_DB`,
`ODOO_USER` and `ODOO_API_KEY` (or `ODOO_PASSWORD`). Credentials are never
written in the code. The RFQ is left in draft; a buyer confirms it in Odoo
(Purchase › Requests for Quotation › Confirm Order).

Seeds: every random number is drawn from seed 2026 unless a `--seed` is
given; the same command gives the same tables.

## Optimization model

```
TC(Q) = D·c(Q) + (D/Q)·S + h·c(Q)·Q/2
```

`D` annual demand, `S` fixed cost per order, `h` annual holding rate
(fraction of unit cost), `c(Q)` average unit cost of an order of `Q` units.
`TC` is convex inside every tier, so the best whole-unit `Q` of a tier is the
floor or ceiling of its stationary point, clipped to the tier's feasible
range; the optimizer compares these few candidates. Constraints: `Q ≤ W`
(capacity), purchase cost of one order `≤ B` (budget), `Q ≤ D·T` (shelf life).

Worked example (D = 1,200/year, S = 50, h = 20 %; prices 10.00 for 1–99,
9.50 for 100–499, 9.00 for 500+):

| Case | Q | Annual total cost |
|---|---|---|
| EOQ at the 9.50 tier price | 251 | 11,877.49 |
| All-units optimum | **500** | **11,370.00** |
| All-units, 3-month shelf life (Q ≤ 300) | 251 | 11,877.49 |
| Incremental optimum | 682 | 12,057.78 |

## Results

**Data.** 1,067,371 rows → 1,003,214 after cleaning (sheet overlap 22,523,
duplicates 11,812, cancellations 19,104, quantity ≤ 0 3,393, price ≤ 0
2,626, non-product codes 4,699). Daily series on calendar days (604 of 739
days have sales; no Saturday sales, closed on bank holidays). Calibration
01.12.2009–31.05.2011, held out 01.06.2011–09.12.2011. Selected: 40 products
sold in all 18 calibration months with at least 1,000 units — all 11 erratic
and 2 intermittent products that qualify, plus 27 lumpy ones. No product is
smooth: wholesale orders make daily sizes highly variable (CV² > 0.49).

**Generator.** Erratic: STL (period 7) + 14-day block bootstrap of the
residuals. Lumpy/intermittent: occurrence and size resampled separately
within ±28 days. 39 of 40 products are within all tolerances (mean ±10 %,
CV ±20 %, zero share ±0.10, ADI ±15 %, CV² ±30 %, lag-1/lag-7 ACF ±0.15);
the exception is 20727, whose CV is 25 % too low.

**Policies** (640 calibrated scenarios, seed 2026, A = 100):

| Policy | Cost index | Discount captured | Avg. stock (A = 100) | Expired stock | Orders breaking a constraint |
|---|---|---|---|---|---|
| A static min/max | 100.0 | 2.7 % | 100 | 2.1 % | 15.5 % |
| B classic EOQ | 99.9 | 1.3 % | 91 | 0.7 % | 2.5 % |
| C discount-aware | 105.5 | 9.6 % | 258 | 7.4 % | 37.5 % |
| **D discount-aware + constraints** | **96.4** | 6.9 % | 185 | 1.7 % | **0 %** |

* **RQ1:** D is 3.6 % cheaper than A (95 % CI 3.0–4.1 %, cheaper in 74 % of
  scenarios) and 3.3 % cheaper than B (2.9–3.8 %, cheaper in 66 %, tied in
  19 %).
* **RQ2:** saving over B 5.6 % with all-units, 1.0 % with incremental tiers.
* **Held-out real demand (Jun–Dec 2011, run once):** same ranking
  D < B < A < C. D saves 2.3 % over A (1.4–3.2 %) and 1.3 % over B
  (0.4–2.1 %), less than on generated demand. With incremental tiers
  (−1.3 %, CI −2.7–0.1 %) and with a shelf-life limit (−1.2 %) D is not
  cheaper than B on the held-out data.
* **RQ3 (sensitivity, `outputs/tables/sensitivity.csv`):** the discount
  stops paying off when it is shallow — at a 1 % deepest discount D saves
  0.1 % over B (CI −0.01–0.20 %), at 2 % 0.3 %, at ≥ 10 % 2.8 % or more —
  and when the break is far above the EOQ (at 8× EOQ D takes the discount in
  33 % of scenarios and saves 1.3 %). The holding rate (10–50 %) changes D's
  saving little (3.0–3.2 %) but lowers how often the discount is taken
  (87 % → 69 %). Taking the discount without constraints (C) costs more than
  EOQ at nearly every level, mainly through expired stock.

**Odoo demonstration** (Odoo 17.0 in Docker, log `03_Code/outputs/logs/odoo_e2e.log`,
screenshots `03_Code/outputs/screenshots/`):

| Scenario | Result in Odoo |
|---|---|
| 1. Worked example | draft RFQ 500 units at 9.00 (untaxed 4,500.00) |
| 2. Shelf life 90 days | draft RFQ 251 units at 9.50, binding: shelf life |
| 3. Budget 4,000 | draft RFQ 251 units at 9.50, binding: budget |
| 4. Incremental tiers | draft RFQ 682 units at 9.4384 average unit cost (6,436.99; model 6,437.00 — 1-cent rounding) |
| 5. Online Retail II product 85123A | draft RFQ 7,701 units at 34.11 (generated tiers) |
| 6. Buyer confirms in the Odoo UI | P00011 state "Purchase Order" |
| 7. Errors (no price lines, budget below one unit, wrong password) | one-line message, exit code 2, no RFQ |

Odoo adds its default 15 % purchase tax to the order total; the model works
with prices before tax. Running `odoo_seed.py` twice creates no duplicates.

**Tests:** 478 passed including the 5 live Odoo tests
(`outputs/logs/final_pytest.txt`); statement coverage of `qdopt` 99 %
(`outputs/logs/coverage.txt`).

Synthetic preliminary results (500 scenarios, `outputs/tables/summary_by_policy.csv`)
are kept for comparison: D index 93.4, 6.6 % cheaper than A, 2.3 % than B.

## Limitations

* Price tiers, costs and constraints are generated (Online Retail II has no
  supplier tiers); only demand is real.
* The 40 products are high-volume items of one wholesaler; no smooth product
  exists in the selection.
* Single item, single supplier; no shared capacity across items; no
  volume-over-time discounts (final document, Section 7.2).
* Odoo: tested on a local Odoo 17.0 Community container, not in production.
