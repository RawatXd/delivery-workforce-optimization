# Intelligent Delivery Partner Workforce Scheduling and Optimization

An end-to-end decision-support project for delivery workforce planning. It forecasts hourly order demand with machine learning, schedules delivery partners with a mixed-integer linear program (MILP), simulates operating scenarios, and checks the optimized schedule against a rule-based baseline with statistical tests. Results are presented in a Streamlit app.

## Data

- **Source:** Kaggle food delivery dataset (Gaurav Malik), `train.csv`, 45,593 orders, 31 Mar 2022 is the day used for scheduling.
- **Limitation:** The dataset covers about 8 weeks (Feb to Apr 2022) and does not reach the 2 to 3 million rows originally targeted.
- **Synthetic data:** The dataset has no partner, shift, cost or availability information. These are generated in `src/optimization.py` with seed 42 and are labelled as assumptions. They are not company data.

## Method

1. **Cleaning and EDA** (`src/preprocessing.py`): placeholder text ("NaN") converted to missing values, target converted to numeric, timestamps built.
2. **Feature engineering**: zone-hour demand, time features, lags 1, 24 and 168, and a 24-hour rolling mean. Only past values are used.
3. **Forecasting** (`src/forecasting.py`): chronological 70/15/15 split. Random Forest is compared with a seasonal naive baseline.
4. **MILP scheduling** (`src/optimization.py`): binary assignment and shift variables, continuous unserved-orders variables, demand coverage, availability, maximum hours and fixed-shift constraints, solved with Pyomo and HiGHS.
5. **Simulation** (`src/simulation.py`): eight demand, availability, weather and cost scenarios.
6. **Statistical validation** (`src/statistical_testing.py`): paired t-test, Wilcoxon test, bootstrap confidence intervals and Cohen's d, on hourly pairs.

## Key results (31 March 2022)

| Metric                 | Baseline | Optimized |
| ---------------------- | -------- | --------- |
| Unserved orders        | 177.59   | 13.38     |
| Coverage               | 80.18%   | 98.51%    |
| Partner-hours on shift | 261      | 232       |
| Workforce cost         | 46,256   | 46,019    |

Random Forest on the test set: MAE 2.94, RMSE 5.55, WAPE 14.05%. Seasonal naive: WAPE 91.24%.

Unserved-orders difference (baseline minus optimized) is 6.84 per hour, 95% CI [2.41, 11.78], paired t p = 0.011, Wilcoxon p = 0.018, Cohen's d = 0.57.

## Limitations

- Results come from one day of synthetic partner data. They show a scheduling improvement in this model, not a measured real-world effect.
- The optimized schedule covers 98.5% of forecast demand, but misses some orders between midnight and 16:00.
- Scenario results depend on the synthetic partner pool, which was sized to match peak demand.

## Project structure

```
data/        raw, processed and synthetic data
notebooks/   01 to 10, run in order
src/         reusable modules used by the notebooks and the app
app/app.py   Streamlit application (five sections)
models/      saved Random Forest model
reports/     outputs
tests/       tests
```

## Running the project

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Run the notebooks in order, then start the app.
