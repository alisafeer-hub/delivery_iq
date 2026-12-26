Assignment Requirements:



1\. Problem framing \& leakage check: state your target y, your safe features X, and at least 1 column you rejected (PII such as phone/name/CNIC, or future leakage).

2\. Leakage-aware split: split the data (train / validation / sealed test, or a stratified split) with random\_state=42 BEFORE fitting any imputer, encoder or scaler.

3\. Preprocessing pipeline: SimpleImputer, OneHotEncoder and StandardScaler inside a ColumnTransformer + Pipeline.

4\. Baseline + at least 2 candidate models: compare a Dummy baseline against at least 2 real models (e.g. LogisticRegression, DecisionTree, RandomForest, LinearRegression) on the exact same validation split.

5\. Metrics \& error analysis:

&#x20;  - Classification: confusion matrix (TN, FP, FN, TP), precision, recall, F1 and your chosen cutoff.

&#x20;  - Regression: MAE, RMSE and R².

&#x20;  - Explain 1 to 2 specific mistakes (e.g. one false alarm FP and one missed case FN).

6\. Saved pipeline \& input validation: save the winning Pipeline with joblib.dump(), reload it in predict.py with joblib.load(), and reject invalid inputs (negative distance, out-of-range scores) BEFORE calling .predict() / .predict\_proba().

7\. Streamlit UI (app.py): live single-row prediction plus batch CSV upload.

8\. Documentation:

&#x20;  - README.md with setup and run commands.

&#x20;  - MODEL\_CARD.md covering intended use, dataset, validation metrics, cutoff/model choice, subgroup fairness or limitations, and 1 example of when NOT to use ML.



Stretch: GridSearchCV tuning or a K-Means customer grouping tab.



Grading (100%): Problem framing \& data handling 20, Pipeline \& reproducibility 20, Evaluation \& error analysis 20, Streamlit app 15, Code clarity \& documentation 10, Responsible-use discussion (fairness, drift, when not to use ML; covered in MODEL\_CARD.md) 15.

