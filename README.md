# Airline Customer Satisfaction

Predicts whether an airline passenger is satisfied or not from flight and service details. A LightGBM model reaches 94.4% accuracy on a held-out test split of 20,781 passengers.

<p align="center">
  <img src="images/satisfaction-by-class.png" alt="Satisfaction by travel class" width="600">
</p>
## Overview
The data is the public [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) dataset from Kaggle. The training file has 103,904 passengers and 25 columns: passenger details (gender, age, customer type), trip details (travel type, class, distance, delays) and 14 service ratings on a 0 to 5 scale. The target is `satisfaction` ("satisfied" or "neutral or dissatisfied"). The project cleans the data, adds delay features, selects the 12 most informative features and compares ten classifiers.

## Results
Final LightGBM model, 80/20 train/test split of the Kaggle training file:

| Metric (weighted) | Score |
|-------------------|-------|
| Accuracy | 0.9438 |
| Precision | 0.9441 |
| Recall | 0.9438 |
| F1 score | 0.9437 |

The classes are close to balanced (58,879 neutral or dissatisfied, 45,025 satisfied), so accuracy is a fair summary. In an earlier comparison run that used all 25 features, LightGBM (0.9626), XGBoost (0.9620) and Random Forest (0.9612) scored highest, and Logistic Regression scored 0.8398.

Limitations: the model is evaluated on a split of the Kaggle training file only. The separate Kaggle test file is not used. No hyperparameter tuning or cross-validation was done.

## Approach
- Drop the index and `id` columns. Cap outliers in flight distance, delays and check-in rating with the 1.5 x IQR rule. Fill missing arrival delays with the median.
- Add features: `Total Delay` (departure + arrival delay), `Delay Ratio` (total delay / flight distance) and `Age Group` (age bins).
- Label encode the text columns.
- Select the top 12 features by mutual information. The strongest are online boarding, delay ratio, inflight wifi service, class and type of travel.
- Compare ten classifiers (Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, SVC, KNN, Naive Bayes, Decision Tree, LightGBM, XGBoost), then train and save the final LightGBM model.

## Exploratory analysis
The EDA notebook uses a 9,009-row sample of the training file that is included in this repository. Key points from that sample:
- Business travelers (70% of passengers) are much more often satisfied than personal travelers.
- Business class passengers are mostly satisfied. Most Eco and Eco Plus passengers are neutral or dissatisfied.
- Inflight wifi service and ease of online booking have the lowest average ratings (about 2.7 out of 5).

<p align="center">
  <img src="images/correlation-heatmap.png" alt="Correlation between numeric features" width="600">
</p>
## Project structure
```
airline-satisfaction/
├── data/
│   └── train-sample.csv          # first 9,009 rows of the Kaggle training file
├── images/
│   ├── correlation-heatmap.png
│   ├── satisfaction-by-class.png
│   └── satisfaction-by-travel-type.png
├── notebooks/
│   ├── airline-satisfaction-eda.ipynb     # exploratory analysis on the sample
│   └── airline-satisfaction-model.ipynb   # cleaning, features and models on the full data
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally
```bash
git clone https://github.com/anuragduttaind/airline-satisfaction.git
cd airline-satisfaction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/airline-satisfaction-eda.ipynb
```
The model notebook needs the full training file. Download `train.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) and save it as `data/train.csv` (it is not included in this repository). Then open `notebooks/airline-satisfaction-model.ipynb`.

## Tech stack
Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Matplotlib, seaborn, Jupyter
