# Restaurant Growth Potential Modeling & Strategic Classification System

SkyCity Auckland Restaurants & Bars | Unified Mentor internship project

## Problem
Not all restaurants should follow the same growth strategy. This project classifies
1,696 Auckland restaurants, scores each with a Growth Potential Index (GPI), and
recommends a strategy: Optimize, Rebalance channels, or Hold / stabilize.

## Approach
1. EDA and data-quality checks
2. Feature selection (10 non-redundant features), Yeo-Johnson transform, standardisation
3. PCA, then K-Means (k=4), compared with hierarchical (Ward) clustering and DBSCAN
4. KPIs and a Growth Potential Index from four pillars (growth, cost resilience,
   channel balance, logistics scalability)
5. Rule-based strategy recommendations
6. Streamlit dashboard

## Key findings
- Uber Eats and DoorDash carry about 61% of orders but about 5% of net profit
- All 408 loss-making restaurants are Full-service
- Four archetypes: Stable High Performers, High-Growth Aggregator-Led,
  Overextended Low Return, Aggregator-Dependent Low Growth

## Run the dashboard
pip install -r requirements.txt
streamlit run app.py

## Tools
Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Plotly, Streamlit

## Limitations
Single snapshot of data; clusters overlap (low silhouette scores); GPI weights and
thresholds are judgement-based.

## Author
Anshika | ML Engineer Intern, Unified Mentor
