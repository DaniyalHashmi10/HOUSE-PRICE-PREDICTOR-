# Housing Price Prediction

A machine learning model that predicts house prices based on property features such as area, number of bedrooms/bathrooms, amenities, and furnishing status.

## Problem Statement

Given structural and amenity details of a house, predict its market price. This is a **regression problem** — the target variable (`price`) is a continuous numeric value.

 Dataset

- **Size:** 545 rows, 13 features
- **Features:** area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus
- **Target:** price
- No missing values were present in the dataset.

 Approach

1. **Data Preprocessing**
   - Verified data completeness (no missing values)
   - Encoded binary categorical features (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`) using **Label Encoding**
   - Encoded the multi-category `furnishingstatus` feature using **One-Hot Encoding** (`drop_first=True` to avoid multicollinearity)

2. Model Training**
   - Split data into 80% training / 20% testing sets
   - Trained and compared two models:
     - **Linear Regression**
     - **Random Forest Regressor**

3. Evaluation**
   - Compared models using Mean Absolute Error (MAE) and R² Score
   - Benchmarked against a baseline (mean-prediction) model to confirm the model is learning meaningful patterns, not just guessing

 Results

| Model | MAE | R² Score |
|---|---|---|
| Baseline (mean prediction) | 1,748,625 | — |
| Linear Regression | 970,043 | 0.653 |
| Random Forest Regressor | 1,022,560 | 0.611 |

Linear Regression outperformed Random Forest** on this dataset and was selected as the final model. This highlights that more complex models don't always perform better — particularly on smaller datasets (545 rows) where Random Forest has less room to generalize, and where the underlying feature-price relationships appear largely linear.

The final model achieves a **~45% lower error than the baseline**, confirming it captures meaningful predictive signal rather than guessing the average price.

 Feature Importance

Using Random Forest's feature importance scores, the most influential predictors of price were:

1. **Area** (46.8%) — by far the strongest driver of price
2. **Bathrooms** (15.2%)
3. **Air conditioning** (6.3%)
4. Parking, stories, and bedrooms each contributed 5-6%

This aligns with real-world real estate intuition, where square footage is typically the dominant price factor.

 Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (LinearRegression, RandomForestRegressor, preprocessing, metrics)

 Project Structure

housing-price-prediction/
├── housing_price_model.ipynb   # Full notebook: EDA, preprocessing, training, evaluation
├── Housing.csv                 # Dataset
├── README.md
└── app.py                      # Streamlit demo (optional)
```

 How to Run

bash
pip install pandas numpy scikit-learn
jupyter notebook housing_price_model.ipynb
```

## Future Improvements

- Hyperparameter tuning for Random Forest (`n_estimators`, `max_depth`)
- Cross-validation for more robust performance estimates
- Feature engineering (e.g. price per square foot, interaction terms)
- Try Gradient Boosting / XGBoost for comparison
