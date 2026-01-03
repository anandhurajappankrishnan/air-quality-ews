\# Air Quality Early Warning System (EWS) – Delhi \& Beijing



\## Overview

This project implements an end-to-end \*\*Air Quality Early Warning System (EWS)\*\* with a focus on \*\*reproducible Data Engineering and ML evaluation\*\*. It uses air-quality datasets from \*\*Delhi (daily)\*\* and \*\*Beijing (hourly, multi-station)\*\* and produces \*\*publication-style tables and figures (RQ1–RQ7)\*\*.  

The entire workflow is automated using \*\*Apache Airflow\*\*.



\## Key Features

\- Ingestion + aggregation of \*\*Beijing multi-station hourly data\*\* into a \*\*daily city-level dataset\*\*

\- Data cleaning + quality reporting (missing values, outliers, variance retained)

\- Temporal feature engineering (lags, rolling windows, cyclical features)

\- Model benchmarking (accuracy vs training time/memory trade-offs)

\- Cross-city generalization (Delhi ↔ Beijing transfer learning evaluation)

\- Interpretability (feature influence proxy)

\- Extreme event sensitivity analysis (hazardous event recall)

\- End-to-end automation with an \*\*Airflow DAG\*\* (one-click reproduction)



---



\## Project Structure

air\_quality\_ews/

├── dags/

│ └── air\_quality\_pipeline\_dag.py

├── data/

│ ├── delhi/

│ │ └── final\_dataset.csv

│ ├── beijing/

│ │ └── PRSA\_Data\_\*.csv

│ └── beijing\_daily.csv

├── src/

│ ├── data\_ingestion/

│ │ └── merge\_beijing.py

│ └── evaluation/

│ ├── rq1\_data\_engineering.py

│ ├── rq2\_temporal\_features.py

│ ├── rq3\_algorithmic\_tradeoffs.py

│ ├── rq4\_cross\_city.py

│ ├── rq5\_interpretability.py

│ ├── rq6\_extreme\_events.py

│ └── rq7\_pipeline\_effectiveness.py

├── Figures/

├── Tables/

├── requirements.txt

└── README.md



yaml

Copy code



---



\## Datasets

\### Delhi

\- File: `data/delhi/final\_dataset.csv`

\- Used directly for RQ1–RQ3 and RQ5–RQ7 (already consolidated).



\### Beijing

\- Folder: `data/beijing/` (12 station CSV files)

\- Requires ingestion and aggregation.

\- Output: `data/beijing\_daily.csv`

\- Used for cross-city analysis (RQ4).



---



\## How to Run (Manual)

Activate your environment:

```bash

source ~/airflow\_venv/bin/activate

1\) Merge Beijing -> daily

bash

Copy code

python3 -c "from src.data\_ingestion.merge\_beijing import merge\_beijing\_daily; merge\_beijing\_daily('data/beijing','data/beijing\_daily.csv')"

2\) Run Research Questions

RQ1:



bash

Copy code

python3 -c "from src.evaluation.rq1\_data\_engineering import run\_rq1; run\_rq1('data/delhi/final\_dataset.csv','Figures','Tables')"

RQ2:



bash

Copy code

python3 -c "from src.evaluation.rq2\_temporal\_features import run\_rq2; run\_rq2('data/delhi/final\_dataset.csv','Figures','Tables')"

RQ3:



bash

Copy code

python3 -c "from src.evaluation.rq3\_algorithmic\_tradeoffs import run\_rq3; run\_rq3('data/delhi/final\_dataset.csv','Figures','Tables')"

RQ4:



bash

Copy code

python3 -c "from src.evaluation.rq4\_cross\_city import run\_rq4; run\_rq4('data/delhi/final\_dataset.csv','data/beijing\_daily.csv','Figures','Tables')"

RQ5:



bash

Copy code

python3 -c "from src.evaluation.rq5\_interpretability import run\_rq5; run\_rq5('data/delhi/final\_dataset.csv','Figures','Tables')"

RQ6:



bash

Copy code

python3 -c "from src.evaluation.rq6\_extreme\_events import run\_rq6; run\_rq6('data/delhi/final\_dataset.csv','Figures','Tables')"

RQ7:



bash

Copy code

python3 -c "from src.evaluation.rq7\_pipeline\_effectiveness import run\_rq7; run\_rq7('Tables','Figures')"



