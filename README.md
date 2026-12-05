# CRM & ERP Revenue Intelligence Lakehouse

A Databricks prototype that brings together sales pipeline (CRM), product catalog (ERP), account master, and sales team (HR) data into one governed source for revenue reporting. It finds stalled deals and predicts which open opportunities are most likely to close.

**What it delivers to the business**

- **One trusted view of every opportunity.** Four source systems are reconciled into a single cleaned table, with data quality issues flagged instead of silently dropped.
- **Executive performance KPIs.** Win rate, won revenue, sales cycle length, and discounting by region and manager.
- **Early warning on stalled deals.** Open deals that have been in progress longer than 75% of past won deals for the same product are flagged.
- **Probability-weighted pipeline.** A machine learning model scores every open deal so forecasts reflect likely revenue, not just the total pipeline value.

Built on Unity Catalog (`ifs_crm` catalog), Delta Lake, PySpark, Databricks SQL, and scikit-learn.

---

## CRM Sales Opportunities Dataset

- **Source:** [Kaggle – CRM + Sales + Opportunities](https://www.kaggle.com/datasets/innocentmfa/crm-sales-opportunities)
- **Tables:**
  - `accounts.csv`: Customer firmographics (sector, revenue, employees, location, parent company)
  - `products.csv`: Hardware product catalog, series, and suggested retail price
  - `sales_teams.csv`: Sales agents, managers, and regional offices
  - `sales_pipeline.csv`: ~8,800 opportunity records (`Prospecting`, `Engaging`, `Won`, `Lost`) with engage/close dates and deal values
  - `data_dictionary.csv`: Field-level definitions

---

## Architecture

The pipeline follows the Medallion pattern: raw data lands in **Bronze**, is cleaned and joined in **Silver**, and is turned into business-ready outputs in **Gold**.

```
  SOURCE SYSTEMS                BRONZE  (ifs_crm.bronze)           SILVER  (ifs_crm.silver)              GOLD  (ifs_crm.gold)
  (CSV in UC Volume)            raw data, full reload              cleaned, joined, governed             business-ready outputs
 ┌──────────────────┐          ┌──────────────────────┐
 │ sales_pipeline   │ (CRM) ──▶│ raw_sales_pipeline   │──┐                                        ┌──────────────────────────┐
 └──────────────────┘          └──────────────────────┘  │                                     ┌─▶│ regional_performance     │ KPIs by region/manager
 ┌──────────────────┐          ┌──────────────────────┐  │   ┌──────────────────────────────┐  │  └──────────────────────────┘
 │ products         │ (ERP) ──▶│ raw_products         │──┤   │ enriched_opportunities       │  │  ┌──────────────────────────┐
 └──────────────────┘          └──────────────────────┘  ├──▶│  • 4 anomaly rules applied   │──┼─▶│ stalled_pipeline_alerts  │ deals past P75 cycle
 ┌──────────────────┐          ┌──────────────────────┐  │   │  • dq_status flag per row    │  │  └──────────────────────────┘
 │ accounts         │ (CRM) ──▶│ raw_accounts         │──┤   │  • MERGE upsert (idempotent) │  │  ┌──────────────────────────┐
 └──────────────────┘          └──────────────────────┘  │   │  • UC governance tags        │  └─▶│ engaging_deal_scores     │ ML win probability
 ┌──────────────────┐          ┌──────────────────────┐  │   └──────────────────────────────┘     └──────────────────────────┘
 │ sales_teams      │ (HR)  ──▶│ raw_sales_teams      │──┘                                                   │
 └──────────────────┘          └──────────────────────┘                                                      ▼
                                 + _ingested_at                                                       Databricks AI/BI
                                 + _source_file                                                         Dashboard
```

| Notebook | Layer | What it does |
|---|---|---|
| `00_setup_schemas.ipynb` | Setup | Creates the `ifs_crm` catalog, the `bronze`/`silver`/`gold` schemas, and the `raw_files` volume |
| `01_bronze_ingestion.ipynb` | Bronze | Loads the four CSVs into Delta tables and adds audit columns |
| `02_silver_transformation.ipynb` | Silver | Cleans and joins the sources, applies data quality rules, upserts with `MERGE`, and sets governance tags |
| `03_gold_analytics_and_ml.ipynb` | Gold | Builds the KPI and stalled-deal tables and trains and scores the win-probability model |

### Data lineage

Unity Catalog records lineage automatically, so every Gold output can be traced back through Silver to the original Bronze source columns.

![Unity Catalog lineage for ifs_crm.silver.enriched_opportunities](assets/lineage.jpeg)

---

## Data quality: upstream anomalies caught in Silver

| # | Anomaly | Source | Business impact if left unfixed | Silver fix |
|---|---|---|---|---|
| 1 | **Broken product key.** The pipeline uses `GTXPro`, but the ERP catalog uses `GTX Pro` | CRM ↔ ERP | Those deals can't be matched to the catalog, so list price and discount analysis are lost | Normalize to `GTX Pro` and trim whitespace before the join |
| 2 | **Sector typo:** `technolgy` | Accounts | Technology revenue is split across two sector labels | Remap to `technology` |
| 3 | **Stage-dependent nulls.** Some deals have a null `account` or `close_value` | CRM | Closed revenue can't be attributed to a customer, while open deals are wrongly treated as defects | Stage-aware `dq_status`. **Won/Lost** deals require a non-null `account`: a missing one is flagged `INVALID_MISSING_ACCOUNT`. **Open** deals (`Prospecting`/`Engaging`) have no final value yet, so a null `close_value` is allowed, and a missing account is labeled `OPEN_UNASSIGNED_ACCOUNT`. All other rows are `VALID`. Rows are flagged, not dropped |
| 4 | **Subsidiary hierarchy.** Subsidiaries are listed as separate accounts | Accounts | Customer revenue concentration is understated | `parent_account = COALESCE(subsidiary_of, account)` rolls revenue up to the parent company |

Silver also converts dates and monetary values to proper types and adds `sales_cycle_days` and `price_variance` (close value minus list price, where a negative value means a discount). The load is an idempotent `MERGE` on `opportunity_id`, so re-running the notebook never creates duplicates. The table carries Unity Catalog tags (`layer=silver`, `domain=ifs_revenue_ops`, `pii=false`), and `close_value` is tagged `sensitivity=commercial_confidential`.

---

## Gold: win-probability model

`ifs_crm.gold.engaging_deal_scores` estimates how likely each open deal in the **Engaging** stage is to close as Won.

| | |
|---|---|
| **Algorithm** | scikit-learn `RandomForestClassifier` (100 trees, `max_depth=6`, `random_state=42` for reproducibility) |
| **Training data** | All historical closed deals (Won = 1, Lost = 0) from the Silver table |
| **Features** | Categorical: `product`, `product_series`, `sector`, `regional_office` (one-hot encoded, unseen values ignored). Numeric: `list_price`, `account_annual_revenue_m` (missing values filled with the median) |
| **Scored population** | Deals currently in the `Engaging` stage |
| **Outputs** | `win_probability` (0–1) and `expected_weighted_revenue = list_price × win_probability`, plus a `_scored_at` timestamp |

The preprocessing and the model are one scikit-learn `Pipeline`, so training and scoring always apply the same transformations.

**Prototype limitations:** the model has no hold-out evaluation or calibration yet, it isn't tracked in MLflow, and it trains on the driver node via `toPandas()`. These are the next steps before using it in production forecasting.

### Executive dashboard

The Gold tables feed a Databricks AI/BI dashboard showing the top 10 opportunities by expected weighted revenue, weighted pipeline by regional office, and won revenue by manager.

![Revenue intelligence dashboard](assets/dashboard.png)

---

## Running it

**In Databricks**

1. Run `00_setup_schemas.ipynb` to create the catalog, schemas, and volume.
2. Upload `accounts.csv`, `products.csv`, `sales_teams.csv`, and `sales_pipeline.csv` to `/Volumes/ifs_crm/bronze/raw_files/`.
3. Run notebooks `01` → `02` → `03` in order. Each one can safely be re-run.

**Tests (local, no Spark required)**

`tests/test_silver_quality.py` checks pandas copies of the four Silver rules above against sample data (12 tests). Run these commands from the repository root:

```bash
pip install pandas pytest
pytest tests/test_silver_quality.py -v
```

The suite also checks that closed (Won/Lost) deals have a non-null `close_value`. The notebook's `dq_status` doesn't enforce this yet.

These tests check pandas copies of the Silver logic, not the PySpark code itself. If you change a rule in `02_silver_transformation.ipynb`, update its copy in the test file as well.
