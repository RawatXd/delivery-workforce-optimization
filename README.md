
# 🚚 Intelligent Delivery Partner Workforce Scheduling and Optimization

An end-to-end Supply Chain Analytics and Operations Research project focused on optimizing delivery partner allocation based on hourly order demand.

The project combines **Python, SQL, Machine Learning, Mathematical Optimization (MILP), Statistical Analysis, and Streamlit** to develop a data-driven workforce scheduling system.

The objective is to forecast delivery demand, determine the optimal number of delivery partners required across different time slots and zones, minimize workforce costs, and improve demand coverage.

---

## 🎯 Business Problem

Food delivery platforms experience fluctuating order demand throughout the day.

During peak hours, insufficient delivery partners can result in delayed or unserved orders. During low-demand periods, excess workforce capacity can increase operational costs.

The project addresses the following business questions:

- How can hourly delivery demand be forecasted accurately?
- How many delivery partners are required in each time slot?
- How can delivery partners be allocated across different zones?
- How can workforce costs be minimized while maintaining demand coverage?
- How would the workforce schedule perform under different operational scenarios?
- Does the optimized schedule perform significantly better than a baseline schedule?

---

## 🎯 Project Objectives

1. Analyze historical food delivery data to understand demand patterns.
2. Perform data cleaning, exploratory data analysis, and feature engineering.
3. Forecast hourly delivery demand using Machine Learning.
4. Formulate a Mixed-Integer Linear Programming (MILP) model for workforce scheduling.
5. Optimize delivery partner allocation while considering availability, capacity, and operational constraints.
6. Simulate different business scenarios to evaluate operational performance.
7. Statistically validate the optimized schedule against a baseline approach.
8. Develop an interactive Streamlit dashboard for decision support.

---

## 🛠️ Tech Stack

| Technology | Application |
|---|---|
| Python | Data analysis and model development |
| SQL | Business-oriented data analysis |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Exploratory data analysis |
| Scikit-learn | Demand forecasting |
| Random Forest | Predictive modelling |
| Pyomo | Mathematical optimization |
| HiGHS | MILP optimization solver |
| SciPy | Statistical hypothesis testing |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Analysis and experimentation |
| Git & GitHub | Version control |

---

## 📊 Dataset

**Source:** Kaggle Food Delivery Dataset by Gaurav Malik.

- Original dataset: `train.csv`
- Number of records: 45,593 orders
- Data period: February–April 2022
- Scheduling analysis date: 31 March 2022

The dataset contains historical food delivery order information, including order timing, location, delivery conditions, and delivery time.

**Important assumption:**

The original dataset does not contain delivery partner availability, shift information, or workforce costs.

Therefore, delivery partner information is synthetically generated using documented assumptions and a fixed random seed (42).

These synthetic values are used for optimization and simulation rather than being presented as actual company workforce data.

---

## ⚙️ Project Workflow

### Phase 1: Data Understanding and Cleaning
- Understand dataset structure and variables.
- Identify missing values and inconsistent entries.
- Handle placeholder values such as NaN and None.
- Convert delivery time into numerical format.
- Create order timestamps and extract hourly information.

### Phase 2: Exploratory Data Analysis
- Analyze hourly and daily order patterns.
- Examine demand distribution across delivery zones.
- Identify peak-demand periods.
- Understand operational trends and demand variations.

### Phase 3: SQL Business Analysis
- Perform business-oriented analysis using SQL.
- Aggregate order information.
- Analyze delivery demand across relevant dimensions.
- Generate insights to support operational decisions.

### Phase 4: Statistical Analysis
- Apply descriptive statistical techniques.
- Analyze demand distribution and variability.
- Evaluate patterns in historical delivery demand.

### Phase 5: Feature Engineering
Create predictive features for hourly demand forecasting:

- Hour of the day
- Day of the week
- Weekend indicator
- Lag 1
- Lag 24
- Lag 168
- Rolling 24-hour mean

Historical lag features are used to capture short-term and recurring demand patterns.

### Phase 6: Demand Forecasting

A Random Forest Regressor is trained to predict hourly delivery demand.

Model evaluation uses a chronological train-validation-test split:

- Training: 70%
- Validation: 15%
- Testing: 15%

The Random Forest model is compared against a seasonal naive forecasting baseline.

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)

### Phase 7: Mathematical Optimization (MILP)

A Mixed-Integer Linear Programming model is developed using Pyomo.

The objective is to minimize:

- Total workforce cost.
- Penalty associated with unserved delivery demand.

Key model constraints include:

- Demand coverage requirements.
- Delivery partner availability.
- Partner assignment restrictions.
- Maximum working hours.
- Fixed-shift requirements.

The optimization model is solved using the HiGHS solver.

### Phase 8: Workforce Scheduling

The optimized model determines delivery partner assignments across:

- Different delivery zones.
- Hourly time slots.
- Fixed and gig workforce categories.

The resulting schedule is evaluated based on workforce cost, partner utilization, and demand coverage.

### Phase 9: Simulation and Scenario Analysis

Different operational scenarios are evaluated, including:

- Increased delivery demand.
- Higher peak-hour demand.
- Reduced workforce availability.
- Adverse weather conditions.
- Changes in delivery capacity.
- Increased workforce costs.

The objective is to understand how workforce allocation responds to changing operational conditions.

### Phase 10: Statistical Validation

The optimized schedule is compared against a baseline schedule using:

- Paired t-test.
- Wilcoxon signed-rank test.
- Bootstrap confidence intervals.
- Cohen's d effect size.

This helps evaluate whether the observed improvement is statistically meaningful.

---

## 📈 Key Results

### Workforce Optimization Results

Results for 31 March 2022:

| Performance Metric | Baseline | Optimized |
|---|---:|---:|
| Unserved Orders | 177.59 | 13.38 |
| Demand Coverage | 80.18% | 98.51% |
| Partner-hours on Shift | 261 | 232 |
| Workforce Cost | 46,256 | 46,019 |

### Demand Forecasting Results

Random Forest performance on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| MAE | 2.94 |
| RMSE | 5.55 |
| WAPE | 14.05% |

Seasonal naive baseline WAPE: 91.24%.

### Statistical Validation Results

| Statistical Metric | Result |
|---|---:|
| Mean Difference in Unserved Orders per Hour | 6.84 |
| 95% Confidence Interval | [2.41, 11.78] |
| Paired t-test p-value | 0.011 |
| Wilcoxon p-value | 0.018 |
| Cohen's d | 0.57 |

The results indicate improved demand coverage and fewer unserved orders under the optimized scheduling model.

**Note:** These results are based on one scheduling day and a synthetically generated workforce. They demonstrate model-based operational improvements, not independently measured real-world business impact.

---

## 📁 Project Structure

```text
delivery-workforce-optimization/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── train.csv
│   │
│   └── processed/
│       ├── cleaned_train.csv
│       ├── demand_features.csv
│       ├── demand_forecasts_test.csv
│       ├── hourly_city_demand.csv
│       ├── zone_hour_demand.csv
│       ├── baseline_schedule.csv
│       ├── optimized_schedule.csv
│       └── simulation_results.csv
│
├── models/
│   └── random_forest_demand.pkl
│
├── notebooks/
│   ├── 01_understanding.ipynb
│   ├── 02_data_cleaning_and_eda.ipynb
│   ├── 03_sql_business_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_demand_forecasting.ipynb
│   ├── 07_milp_mathematical_formulation.ipynb
│   ├── 08_workforce_optimization.ipynb
│   ├── 09_simulation_and_scenarios.ipynb
│   └── 10_model_validation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── forecasting.py
│   ├── optimization.py
│   ├── simulation.py
│   └── statistical_testing.py
│
├── tests/
│   └── test_modules.py
│
├── retrain_model.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd delivery-workforce-optimization
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

---

## 📊 Streamlit Dashboard

The project includes an interactive Streamlit dashboard with five sections:

1. **Operations Overview:** Displays demand, workforce cost, partner utilization, and demand coverage.
2. **Demand Forecasting:** Compares actual and predicted demand and displays forecasting performance.
3. **Workforce Scheduling:** Displays hourly partner allocation and demand coverage.
4. **Scenario Simulation:** Allows users to modify demand, workforce availability, capacity, and cost assumptions.
5. **Statistical Validation:** Compares baseline and optimized schedules using statistical tests.

---

## ⚠️ Project Limitations

- The historical dataset contains approximately eight weeks of observations.
- Workforce availability, partner costs, and shift patterns are synthetically generated.
- Optimization results are evaluated for a selected scheduling day.
- Scenario results depend on the assumptions used to generate the workforce.
- The results should not be interpreted as verified real-world operational savings.

---

## 🔮 Future Improvements

- Integrate real-time order demand data.
- Incorporate geographical distance and delivery travel time.
- Add vehicle capacity and delivery time-window constraints.
- Introduce more advanced demand forecasting models.
- Incorporate uncertainty into workforce optimization.
- Extend scheduling across multiple days.
- Integrate live operational data through APIs.
- Deploy the dashboard as a cloud-based decision-support application.

---

## 👨‍💻 Author

**[Your Name]**

Interested in Operations Research, Supply Chain Analytics, Data Science, and Mathematical Optimization.

---

## ⭐ Project Objective

To demonstrate how Machine Learning and Operations Research can work together to solve practical supply chain and last-mile delivery challenges through demand forecasting, workforce planning, and cost-efficient resource allocation.
