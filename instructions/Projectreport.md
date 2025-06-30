Project Title:
Forecasting Conflict Hotspots in Sub-Saharan Africa Using ACLED Data

Theme:
Violence & Conflict

Dataset:
ACLED – Armed Conflict Location & Event Data Project
Source: https://acleddata.com/data-export-tool/
Scope: Sub-Saharan Africa, 2016–2024
Format: CSV (event-level structured data including event type, date, location, actors, fatalities)

>>> Main Question:
Can we predict the likelihood of violent conflict in Sub-Saharan regions based on past conflict patterns, involved actors, and event types?

>>> Hypothesis:
We hypothesize that regions with prior protest activity and frequent involvement of government or militia actors are more likely to experience violent conflict in the following year.

>>> Why This Matters:
Forecasting regional violence can help humanitarian organizations, peacekeeping forces, and governments better allocate resources and intervene early to prevent escalation. By identifying patterns in past conflict data, we can build predictive tools to support stability in vulnerable areas.

>>> Planned Methodology:

>> Data Preparation:

Filter ACLED data to include only Sub-Saharan Africa and years 2016–2024.

Clean missing values and standardize key columns (event type, location, actor names).

Create regional aggregations (e.g., by admin region or country).

>> Exploratory Data Analysis (EDA):
 
Visualize frequency and types of violence over time and geography.

Identify top regions and actors associated with conflict.

Use Tableau to build interactive dashboards with:

Year-over-year trend charts

Geographic heatmaps of violence intensity

Breakdown of actor types and event categories

>> Modeling:

Define a binary classification target: Was there a violent conflict in a region the next year?

Engineer features such as past protest counts, fatalities, and actor types.

Train a logistic regression or decision tree model.

Evaluate model performance using accuracy, precision, and recall.

>> Final Outputs:

Tableau dashboard showcasing trends and predictions

Python notebook with all code and analysis

Cleaned dataset and supporting documentation

>>> Tools & Technologies:

Python: pandas, sklearn, matplotlib, seaborn

SQL: SQLite or PostgreSQL for data filtering/aggregation

Tableau: For interactive visualizations and final presentation

(Optional) geopandas for region-level mapping enhancements
