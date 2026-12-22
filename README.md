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
| O3 Odoo integration (draft RFQs, human approval) | Done; Odoo 17.0 in Docker, end-to-end scenarios in `02_Code/outputs/logs/odoo_e2e.log` |
| O4 Scenario generator calibrated on real data (Online Retail II) | Done; 40 products, fidelity within tolerance for 39 of 40 |
| O5 Simulation comparison of four ordering policies | Done; 640 calibrated scenarios, held-out check, sensitivity analysis |

## Package contents

```
├── README.md                    this file
├── 01_Documents/
│   └── ..._Final_Project_Document.docx / .pdf   final report: plan, literature survey, results, team contributions
├── 02_Code/
│   ├── requirements.txt, pytest.ini, .coveragerc
│   ├── qdopt/                   the Python package
│   │   ├── schedule.py          price tiers; all-units and incremental purchase cost
│   │   ├── optimizer.py         optimize(), brute_force(), eoq(), total_cost()
│   │   ├── milp.py              PuLP MILP cross-check of optimize()
│   │   ├── data.py              Online Retail II cleaning, daily series, split, Syntetos classes
│   │   ├── generator.py         calibrated demand generator and fidelity check
│   │   ├── demand.py            synthetic daily demand (first, preliminary comparison)
│   │   ├── scenarios.py         random prices, costs and constraints per scenario
│   │   ├── simulation.py        policies A-D, daily inventory simulation
│   │   ├── experiment.py        batch runs, paired comparison, 95 % CIs
│   │   ├── sensitivity.py       one-factor-at-a-time sensitivity analysis
│   │   ├── odoo_client.py       Odoo XML-RPC client, recommendation, draft RFQ
│   │   └── report.py            figures
│   ├── scripts/                 command-line entry points (see below)
│   ├── config/                  incremental_tiers.json, odoo.example.json
│   ├── odoo/docker-compose.yml  Odoo 17.0 Community + PostgreSQL 16
│   ├── data/processed/          cleaned series of the 40 selected products (raw file in 03_Data/)
│   ├── tests/                   pytest suite
│   └── outputs/                 tables (CSV), figures (PNG), logs, Odoo screenshots
└── 03_Data/
    └── online_retail_II.xlsx    raw Online Retail II data set (UCI no. 502, CC BY 4.0, about 45 MB)
```

## Installation

Python 3.10 or newer (tested with 3.14 on Windows 11).

```bash
cd 02_Code
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest                  # expected without Odoo: 476 passed, 5 skipped
coverage run -m pytest && coverage report
```

The 5 skipped tests need a running Odoo and `ODOO_URL` (step 5 below); with
them, all 481 pass.

## Commands

All commands run from the `02_Code` folder.

**Note:** the scripts write to `outputs/` and overwrite the delivered tables
and figures. To keep them, give `run_simulation.py` another folder, for
example `--out ../my_outputs`.

**1. Worked example and synthetic comparison** (no data needed)

```bash
python scripts/worked_example.py                  # Q = 500, TC = 11,370.00
python scripts/run_simulation.py                  # 500 synthetic scenarios, seed 2026
python scripts/run_simulation.py --cover-days 60  # sensitivity of policy A's cover
```

**2. Data** — the raw *Online Retail II* data set (UCI Machine Learning
Repository, data set no. 502, https://doi.org/10.24432/C5CG6D, CC BY 4.0;
`online_retail_II.xlsx`, about 45 MB, two sheets) is included in `03_Data/`.
The processed files in `data/processed/` are also included, so steps 3-5
work without rerunning this step.

```bash
python scripts/prepare_data.py --raw ../03_Data/online_retail_II.xlsx   # about 2 minutes; writes data/processed/ and outputs/logs/prepare_data.log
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
python scripts/product_level_ci.py                              # CIs clustered by product -> *_product_level_ci.csv
python -m pytest tests/test_pulp_crosscheck.py                  # PuLP cross-check
```

The held-out period was used only once, so the `--holdout` command stops if
`outputs/tables/holdout_results.csv` exists, as it does in this package. To
reproduce the result, add `--out ../my_outputs`; `--force-holdout` overwrites
the delivered files instead.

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

Main findings only; Section 9 of the final document has the full results and
`02_Code/outputs/` the tables, figures and logs.

Policies on 640 calibrated scenarios (40 products, seed 2026, A = 100):

| Policy | Cost index | Discount captured | Avg. stock (A = 100) | Expired stock | Orders breaking a constraint |
|---|---|---|---|---|---|
| A static min/max | 100.0 | 2.7 % | 100 | 2.1 % | 15.5 % |
| B classic EOQ | 99.9 | 1.3 % | 91 | 0.7 % | 2.5 % |
| C discount-aware | 105.5 | 9.6 % | 258 | 7.4 % | 37.5 % |
| **D discount-aware + constraints** | **96.4** | 6.9 % | 185 | 1.7 % | **0 %** |

* **Generated demand:** D is 3.6 % cheaper than A and 3.3 % cheaper than B.
  The saving over B is 5.6 % with all-units tiers but only 1.0 % with
  incremental tiers.
* **Held-out real demand (Jun–Dec 2011):** the ranking is the same
  (D < B < A < C). D saves 2.3 % over A (95 % CI 0.8–3.8 %). Its 1.3 % saving
  over B is not statistically significant (CI −0.4 to 3.0 %), although it is
  with all-units tiers (3.8 %, CI 2.4–5.2 %). These intervals are computed
  over the 40 product means, because scenarios of the same product share one
  demand series (`outputs/tables/holdout_product_level_ci.csv`); the other
  `holdout_*.csv` files treat all 640 scenarios as independent and are
  narrower. With a shelf-life limit D is 0.9 % dearer than B (CI −3.5 to
  1.7 %).
* **Discount depth and break position:** the saving over B is negligible at a
  1 % deepest discount (0.1 %), small at 2 % (0.3 %) and at least 2.8 % from
  10 %. It also shrinks when the price break is far above the EOQ.
* **Ignoring the constraints (C):** the most expensive policy on average. This
  comes from incremental tiers (index 116.8); with all-units tiers C costs
  about the same as D (94.2 against 94.8) but breaks constraints.
* **Odoo:** seven end-to-end scenarios passed on Odoo 17.0, from price lines
  to a draft RFQ and a confirmed purchase order (`outputs/logs/odoo_e2e.log`,
  `outputs/screenshots/`).

## Limitations

* Price tiers, costs and constraints are generated (Online Retail II has no
  supplier tiers); only demand is real.
* The 40 products are high-volume items of one wholesaler; no smooth product
  exists in the selection.
* The service recommends how much to order, not when. Stock on hand is shown
  but does not change the quantity.
* Annual demand is taken from the 365 days up to the product's latest
  confirmed sale, not up to today, so a product that no longer sells still
  gets a recommendation.
* Single item, single supplier; no shared capacity across items; no
  volume-over-time discounts (final document, Section 7.2).
* Odoo: tested on a local Odoo 17.0 Community container, not in production.
