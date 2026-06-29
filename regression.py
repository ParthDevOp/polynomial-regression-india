import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler , PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error

# Load the dataset

data = pd.read_csv("house_price_data.csv")

print(f"Dataset shape: {data.shape}")
print(f"Dataset values: {data.isnull().sum()}")
print(f"Dataset First 5 rows: {data.head()}")

# features and target 

x = data.drop("Price",axis=1)
y = data["Price"]

print(f"Features shape: {x.shape}")
print(f"Target shape: {y.shape}")
print(f"\n feature columns : {x.columns.tolist()}")

# train test split

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print(f"Training set size: {x_train.shape[0]}")
print(f"Testing set size: {x_test.shape[0]}")

# polynomial features

poly_features = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly_features.fit_transform(x_train)
x_test_poly = poly_features.transform(x_test)

print(f"Orignal Features : {x_train.shape[1]}")
print(f"polynominal features : {x_train_poly.shape[1]}")
print(f"\n new feature created by polynominal transformation")

# scale poly features

scaler = StandardScaler()

x_train_poly_scaled = scaler.fit_transform(x_train_poly)
x_test_poly_scaled = scaler.transform(x_test_poly)

print(f"Scaled training features shape: {x_train_poly_scaled.shape}")
print(f"Scaled test features shape: {x_test_poly_scaled.shape}")

# train the model 

poly_model = LinearRegression()
poly_model.fit(x_train_poly_scaled, y_train)

print("Polynomial Regression model trained successfully.")
print(f"Number of Coefficients: {len(poly_model.coef_)}")


# make predictions

y_train_pred = poly_model.predict(x_train_poly_scaled)
y_test_pred = poly_model.predict(x_test_poly_scaled)

print(f"Training prediction shape: {y_train_pred.shape}")
print(f"Testing prediction shape: {y_test_pred.shape}")

# evaluate the model

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

# RMSE
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("=" * 50)
print("polynomial regression results")
print(f"\nTraining R2 Score: {train_r2:.4f}")
print("=" * 50)
print(f"testing R2 score: {test_r2:.4f}")
print(f"\n Test RMSE: rs{test_rmse:.2f}")
print(f"\n Train RMSE: rs{train_rmse:.2f}")
print("=" * 50)

# visual 

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred, alpha=0.5, edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Prices',fontsize = 12)
plt.ylabel('Predicted Prices',fontsize = 12)
plt.title('Polynomial Regression: Actual vs Predicted Prices',fontsize = 14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("polynomial_regression_results.png", dpi=300)
plt.show()



