# Polynomial Regression - Indian House Price Prediction

## Project Overview
This project builds a **Polynomial Regression** model to predict house prices in India using real-world data.

### Dataset
- **Total Records**: 14,620 houses
- **Features**: 22 (area, bedrooms, location, condition, grade, etc.)
- **Target Variable**: Price (₹)
- **Train-Test Split**: 80-20

### Model Details
- **Algorithm**: Polynomial Regression (degree 2)
- **Feature Engineering**: PolynomialFeatures with squared terms and interactions
- **Scaling**: StandardScaler normalization

### Results
| Metric | Train | Test |
|--------|-------|------|
| **R² Score** | 0.9147 | 0.8940 |
| **RMSE (₹)** | 106,731.87 | 122,219.65 |

### Key Findings
-  89.4% of test variance explained (good generalization)
-  Low overfitting (only 2% gap between train and test R²)
-  Polynomial features capture non-linear relationships better than linear model

### Files
- `regression.py` - Complete Polynomial Regression pipeline
- `polynomial_regression_results.png` - Actual vs Predicted scatter plot
- `house_price_data.csv` - Dataset (not included in repo)

### How to Run
```bash
python regression.py
```

### Requirements