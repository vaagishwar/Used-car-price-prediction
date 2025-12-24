import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'size': [1000, 1500, 1200, 1800, 1300],
    'bedrooms': [2, 3, 2, 4, 3],
    'price': [200000, 300000, 250000, 350000, 280000]
}

df = pd.DataFrame(data)

X = df[['size', 'bedrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully!\n")
print(f"Mean Squared Error on test data: {mean_squared_error(y_test, y_pred):,.2f}")
print(f"R2 Score (accuracy): {r2_score(y_test, y_pred):.2f}")
print(f"Coefficients (size, bedrooms): {model.coef_}")
print(f"Intercept: {model.intercept_}\n")

print("--- Predict House Price ---")
try:
    size = float(input("Enter the size of the house in square feet: "))
    bedrooms = int(input("Enter the number of bedrooms: "))
except ValueError:
    print("Invalid input! Please enter numeric values only.")
    exit()

predicted_price = model.predict([[size, bedrooms]])

usd_to_inr = 83
predicted_price_inr = predicted_price[0] * usd_to_inr

print(f"\nPredicted House Price: ${predicted_price[0]:,.2f}")
print(f"Predicted House Price in Rupees: ₹{predicted_price_inr:,.2f}")
