# House Pricing Prediction

This project aims to predict house prices based on various housing features using a machine learning regression approach. The workflow includes exploratory data analysis (EDA), data preprocessing, feature selection, and model building.

## Project Structure
- `data/`
  - `train.csv`: Training dataset containing house features and the target variable (`SalePrice`).
  - `test.csv`: Test dataset for making future predictions.
- `notebooks/`
  - `exploration.ipynb`: Jupyter Notebook containing the data exploration, preprocessing, model training, and evaluation steps.
  - `model.pkl`: The serialized `GradientBoostingRegressor` model saved after training.
- `.venv/`: Python virtual environment containing the project dependencies.

## Data Preprocessing
The following preprocessing steps were applied in the notebook to clean the dataset:
- Dropped columns with excessive missing values (`Alley`, `PoolQC`, `Fence`, `MiscFeature`).
- Filled missing values in `LotFrontage` with the column's median value.
- Handled remaining missing values by filling categorical features with `'None'` and numerical features with `0`.
- Applied `LabelEncoder` to encode all categorical features into a numeric format.

## Model and Evaluation
The model used for predicting house prices is a **Gradient Boosting Regressor** from `scikit-learn` with the following hyperparameters:
- `n_estimators`: 300
- `learning_rate`: 0.05
- `max_depth`: 4

The model was evaluated using an 80/20 train-validation split and achieved the following performance metrics on the validation set:
- **RMSE (Root Mean Squared Error)**: ~$28,517
- **R² Score**: ~0.894

## Top Features
The top 10 features most highly correlated with `SalePrice` were selected for training the final model. These features are:
1. `OverallQual`
2. `GrLivArea`
3. `GarageCars`
4. `GarageArea`
5. `TotalBsmtSF`
6. `1stFlrSF`
7. `FullBath`
8. `TotRmsAbvGrd`
9. `YearBuilt`
10. `YearRemodAdd`

## Dependencies
The project relies on the following Python libraries:
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `joblib`
