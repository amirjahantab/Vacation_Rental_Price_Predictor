# Accommodation Price Prediction

This repository contains a Jupyter notebook for a machine learning regression task aimed at predicting the minimum rental price (`min_price`) of vacation accommodations listed on a rental platform. The project uses a dataset of ~4,776 training samples and ~1,194 test samples, featuring attributes like property types, regions, amenities, ratings, and geospatial data.

The goal is to build a predictive model that captures the relationship between these features and pricing, evaluated using the R² score (target: ≥0.50 for passing evaluation).

## Project Overview
- **Problem Statement**: Given accommodation details (e.g., bedrooms, guest capacity, features like Wi-Fi or pool, location, and ratings), predict the minimum nightly rental price.
- **Dataset**:
  - **Train**: 4,776 rows × 47 columns (including target `min_price`).
  - **Test**: 1,194 rows × 46 columns (no target).
  - Key columns: `id`, `status`, `title`, `description`, `allocation` (e.g., entire_place), `types` (multi-label, e.g., villa, suite), `regions` (multi-label, e.g., rural, urban), `floor_area`, `bedrooms`, `features` (multi-label amenities), ratings (cleanliness, location, etc.), and geospatial info (`geo.lat`, `geo.lng`).
  - Data is stored in `data/train.csv` and `data/test.csv` (UTF-8 encoded).
- **Approach**:
  - **Preprocessing**: Drop irrelevant columns (e.g., text descriptions, URLs). Handle multi-label features (types, regions, rules, features) with `MultiLabelBinarizer`. Encode categoricals with `OrdinalEncoder`, scale numerics with `StandardScaler`. Drop sparse/empty columns (e.g., `additional_safety`).
  - **Feature Engineering**: One-hot encoding for multi-labels expands the feature set to ~93 dimensions.
  - **Modeling**: XGBoost Regressor (`XGBRegressor`) with hyperparameters like 500 estimators, 0.05 learning rate, max_depth=6. Trained on 80/20 train-validation split.
  - **Evaluation**: R² score on validation set: ~0.65.
- **Results**: The model predicts prices with reasonable accuracy, balancing feature complexity and overfitting. Submission format: `submission.csv` with `min_price` column.

## Dependencies
- Python 3.8+
- Key libraries (install via `pip install -r requirements.txt`):
  ```
  numpy
  pandas
  scikit-learn
  xgboost
  ```
- Full `requirements.txt`:
  ```
  numpy==1.24.3
  pandas==2.3.2
  scikit-learn==1.7.2
  xgboost==3.04
  ```

## Setup and Usage
1. **Clone the Repository**:
   ```
   git clone https://github.com/amirjahantab/Vacation_Rental_Price_Predictor.git
   cd Vacation_Rental_Price_Predictor
   ```

2. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

3. **Prepare Data**:
   - Place `train.csv` and `test.csv` in a `data/` folder.
   - Ensure UTF-8 encoding for Persian text.

4. **Run the Notebook**:
   - Open `Accommodation_Prediction.ipynb` in Jupyter:
     ```
     jupyter notebook Accommodation_Prediction.ipynb
     ```
   - Execute cells sequentially. The notebook handles data loading, preprocessing, modeling, evaluation, and generates `submission.csv`.
   - To create the evaluation zip:
     - Run the final cell to produce `result.zip` (includes `submission.csv` and the notebook).

5. **Train Your Own Model**:
   - Modify hyperparameters in the modeling section.
   - Experiment with validation splits or cross-validation for better tuning.

## Evaluation Metric
- **R² Score**: Measures explained variance (higher is better). Validation score: 0.650.
- For competition-style submission, ensure `submission.csv` has exactly one column (`min_price`) with 1,194 rows.

## Potential Improvements
- Hyperparameter tuning with GridSearchCV or Optuna.
- Handle missing values more robustly (e.g., imputation for ratings).
- Incorporate text features from `description` using NLP (e.g., TF-IDF or Persian tokenizers like Hazm).
- Ensemble methods (e.g., stack with GradientBoostingRegressor).
- Geospatial feature engineering (e.g., distance to popular spots).


<hr>

If you have questions or improvements, open an issue!