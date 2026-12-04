# CLAUDE.md

Databricks medallion lakehouse for CRM revenue analytics. All objects live in the Unity Catalog catalog **`ifs_crm`**. Notebooks are Databricks `.ipynb` exports, numbered so they sort in run order. Each one depends on the outputs of the one before it.

| # | Notebook | Default lang | Purpose |
|---|----------|--------------|---------|
| 00 | `00_setup_schemas.ipynb` | SQL | Creates catalog `ifs_crm`, schemas `bronze`/`silver`/`gold`, volume `bronze.raw_files` |
| 01 | `01_bronze_ingestion.ipynb` | Python | Loads raw CSVs into Bronze Delta tables |
| 02 | `02_silver_transformation.ipynb` | Python (+ `%sql` cell) | Cleans, joins, and MERGEs into one Silver table |
| 03 | `03_gold_analytics_and_ml.ipynb` | SQL (+ `%python` cell) | Gold aggregates, stalled-deal alerts, win-probability scoring |

`assets/` holds the dashboard screenshot and lineage diagram. There are no tests, no CI, and no local runtime, because the code runs only inside a Databricks workspace (it uses `spark` and `/Volumes`).

## Architecture

**Bronze (`ifs_crm.bronze`)**: raw data stored as-is.
- Source: `/Volumes/ifs_crm/bronze/raw_files/{accounts,products,sales_teams,sales_pipeline}.csv`
- Tables: `raw_accounts`, `raw_products`, `raw_sales_teams`, `raw_sales_pipeline`
- Read with `header=true` and `inferSchema=true`, then written with `overwrite` and `overwriteSchema=true` (full reload each run)
- Audit columns added: `_ingested_at` (timestamp) and `_source_file` (CSV name)

**Silver (`ifs_crm.silver.enriched_opportunities`)**: one row per `opportunity_id`.
- `sales_pipeline` (CRM) is the driving table. It is **left**-joined to `products` (ERP) on the cleaned product, to `accounts` on `account`, and to `sales_teams` (HR) on `sales_agent`.
- Derived columns: `sales_cycle_days` (close − engage), `list_price` (catalog `sales_price`), `price_variance` (close_value − list_price, where negative means a discount), `parent_account`
- The table is created with an explicit DDL (with column comments) via `CREATE TABLE IF NOT EXISTS`, then loaded **idempotently** with `MERGE INTO ... ON opportunity_id` (`UPDATE SET *` / `INSERT *`) from the temp view `staged_opportunities`
- Governance tags: table `layer=silver, domain=ifs_revenue_ops, pii=false`; column `close_value` `sensitivity=commercial_confidential`

**Gold (`ifs_crm.gold`)**: all tables are read from the Silver table only.
- `regional_performance`: counts, won/lost totals, `win_rate_pct`, won revenue, average won cycle, and average price variance, by `regional_office` × `manager` (CTAS, `CREATE OR REPLACE`)
- `stalled_pipeline_alerts`: `Engaging` deals whose `days_in_stage` exceeds that product's **P75** Won cycle. "Today" is the dataset's max `COALESCE(close_date, engage_date)`, not `current_date()`. The table comment says "median", but the code uses P75.
- `engaging_deal_scores`: a scikit-learn `RandomForestClassifier` (`n_estimators=100, max_depth=6, random_state=42`) is trained on Won/Lost deals and scores `Engaging` deals. Outputs are `win_probability` and `expected_weighted_revenue = list_price × win_probability`, plus `_scored_at`. Training runs on the driver via `toPandas()`.

## Coding conventions

- Always use three-part names: `ifs_crm.<layer>.<table>`. Bronze tables are prefixed `raw_`.
- All tables are Delta. Writes are idempotent: Bronze and Gold use overwrite/`CREATE OR REPLACE`, and Silver uses `MERGE` on the business key.
- Underscore-prefixed columns are pipeline metadata: `_ingested_at`, `_source_file`, `_silver_updated_at`, `_scored_at`.
- Column naming: cleaned intermediates are `<col>_clean` and are aliased back to the plain name in the final select. Units go in the suffix (`_m` = millions, `_days`, `_pct`).
- PySpark style: `from pyspark.sql import functions as F`, chained transforms in parentheses, and DataFrame aliases (`p`, `pr`, `a`, `t`) for joins.
- SQL style: uppercase keywords, a `COMMENT` on every table (and on non-obvious columns), `NULLIF` to guard division, and `ROUND` money to 2 decimals.
- Mix languages using `%sql` / `%python` magic cells that pass data through temp views. Notebooks end with an empty cell (a Databricks export artifact).
- When adding a Silver column, update **both** the PySpark `select` and the SQL DDL. `MERGE ... SET *` needs the two schemas to match.

## Data quality rules (Silver)

| Rule | Implementation |
|------|----------------|
| Broken product FK | `product == 'GTXPro'` → `'GTX Pro'`; otherwise `trim(product)` |
| Sector typo | `sector == 'technolgy'` → `'technology'` |
| Subsidiary rollup | `parent_account = coalesce(subsidiary_of, account)` |
| Type casting | `engage_date`/`close_date` → DATE; `close_value`, `list_price` → DOUBLE |
| `dq_status` | `INVALID_MISSING_ACCOUNT` = null account on a Won/Lost deal; `OPEN_UNASSIGNED_ACCOUNT` = null account on an open deal; otherwise `VALID` |

Deal stages: `Prospecting`, `Engaging`, `Won`, `Lost`. Win rate is calculated as Won / (Won + Lost), so open deals are excluded from the denominator. Rows with `dq_status != 'VALID'` are flagged but **not filtered out**, so Gold consumers must decide how to handle them.
