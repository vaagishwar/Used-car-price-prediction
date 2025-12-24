import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("used_cars_india.csv")


le = LabelEncoder()
df['Brand'] = le.fit_transform(df['Brand'])
df['Model'] = le.fit_transform(df['Model'])
df['Fuel_Type'] = le.fit_transform(df['Fuel_Type'])
df['Transmission'] = le.fit_transform(df['Transmission'])
df['Owner_Type'] = le.fit_transform(df['Owner_Type'])


X = df.drop('Selling_Price_INR', axis=1)
y = df['Selling_Price_INR']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): ₹{mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ₹{rmse:,.2f}")
print(f"R² Score: {r2:.2f}")
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values(by='Coefficient', key=abs, ascending=False)

print("\nFeature Importance:")
print(coef_df)
plt.figure(figsize=(8, 5))
sns.histplot(df['Selling_Price_INR'], bins=30, kde=True, color='skyblue')
plt.title('Distribution of Selling Price (INR)')
plt.xlabel('Selling Price (INR)')
plt.ylabel('Count')
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
avg_price = df.groupby('Brand')['Selling_6Price_INR'].mean().sort_values(ascending=False)
sns.barplot(x=avg_price.values, y=avg_price.index, palette='viridis')
plt.title('Average Selling Price by Brand')
plt.xlabel('Average Price (INR)')
plt.ylabel('Brand Code')
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))
sns.boxplot(x='Fuel_Type', y='Selling_Price_INR', data=df, palette='Set2')
plt.title('Selling Price by Fuel Type')
plt.xlabel('Fuel Type Code')
plt.ylabel('Price (INR)')
plt.tight_layout()
plt.show()


    
sample = {
    'Brand': 'Maruti',
    'Model': 'Swift',
    'Year': 2018,
    'KM_Driven': 30000,
    'Fuel_Type': 'Petrol',
    'Transmission': 'Manual',
    'Owner_Type': 'First Owner',
    'Mileage_kmpl': 20.5,
    'Engine_cc': 1200
}


for col in ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type']:
    sample[col] = le.transform([sample[col]])[0]

sample_df = pd.DataFrame([sample])
predicted_price = model.predict(sample_df)[0]
print(f"\nPredicted Selling Price for Sample Car: ₹{predicted_price:,.2f}")
