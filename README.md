# Where is diabetes concentrated in the US? A county-level spatial analysis

Diabetes does not spread evenly across the country. I used CDC PLACES county estimates to measure how clustered it is (Moran's I), to find the clusters (local Moran / LISA), and to check how much a regression on risk factors explains. All spatial statistics are written from scratch in numpy (nearest-neighbour weights, global and local Moran's I, permutation tests).

## Data

CDC PLACES, county level, 2023 release (https://www.cdc.gov/places/), through the Socrata API. `src/fetch.py` downloads age-adjusted prevalence for 11 measures (diagnosed diabetes, obesity, physical inactivity, smoking, no health insurance, routine checkup, high blood pressure, depression, binge drinking, coronary heart disease, COPD). The county file (about 3 MB) is not stored here, run the script to rebuild it. Result tables are in `data/`.

2,921 counties with all 11 measures in the contiguous US (47 states plus DC listed in the data). That is fewer than the roughly 3,100 counties that exist. I did not check which counties are missing from the release, so some states are covered more thinly than others. Alaska and Hawaii are left out so that "neighbour" means something.

## Method

- Neighbours: the 8 nearest counties by great-circle distance between county centres. Row-standardised weights.
- Moran's I with 999 random permutations for the p-value.
- Local Moran's I per county, conditional permutation test (199 shuffles), flagged at p < 0.01. High-High means a high county among high neighbours, and so on.
- OLS regression of diabetes on five standardised measures, then Moran's I of the residuals.

## Results

- Diabetes is strongly clustered: Moran's I = 0.66 (p = 0.001, the lowest possible with 999 permutations). 0 is no pattern, 1 is perfect clustering. Checkups (0.88), depression and high blood pressure (0.81) are even more clustered. Coronary heart disease is the least (0.56).
- Local clusters: 283 High-High counties (mean diabetes 15.1%) and 139 Low-Low counties (mean 8.2%). Only 13 counties are spatial outliers of the other two types.
- The High-High counties sit in the Deep South: Georgia (67 counties), Mississippi (56), Texas (37), Louisiana (31), Alabama (29), then South Carolina, Arkansas and West Virginia. The Low-Low counties are in Colorado and the Mountain West, northern New England and parts of the Northwest and Upper Midwest.
- Highest county prevalence: Oglala Lakota, South Dakota at 23.8%. It is not flagged as a cluster because the counties around it are lower.
- Regression: five risk factors explain 85% of the county variation (R-squared 0.85). The strongest per-standard-deviation links are no health insurance (+1.11 points), checkups (+0.66), smoking (+0.59) and physical inactivity (+0.56), with obesity at +0.23 once the others are in the model.
- The residuals are still clustered (Moran's I = 0.63). The five factors do not explain why the South is high. Something regional is missing: diet, rurality, income, race and ethnicity, access to care, or just how PLACES estimates are made. Adding the neighbours' average diabetes lowers it to 0.39 but does not remove it.

![map](figures/diabetes_map.png)
![moran](figures/morans_I.png)

## Limits

- PLACES estimates are model-based. CDC fits a small-area model on state survey data plus county demographics, so neighbouring counties are smoothed towards each other. That inflates every Moran's I here. The clustering is real in the broad sense but the exact values are probably too high.
- The regression is ecological: it describes counties, not people. "No health insurance" being the biggest slope is an association and does not show insurance causes diabetes. PLACES also uses some of the same inputs for several measures, so the predictors are not independent of the outcome.
- The "neighbour average" model is plain OLS with the neighbours' average as a regressor. That is biased (a proper spatial lag model needs maximum likelihood) and I used it only to show the residual structure does not disappear.
- Counties vs real-world boundaries: distance between county centres is a rough neighbour definition. Large western counties have far-away neighbours.
- One year of data. This says nothing about change over time.

## Run it

```
pip install numpy pandas requests matplotlib
python src/fetch.py
python src/analyze.py
```
