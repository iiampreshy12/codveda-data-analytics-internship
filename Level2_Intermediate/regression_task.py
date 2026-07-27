import pandas as pd

columns = ['crim', 'zn','indus', 'chas', 'nox', 'rm', 'age', 'dis',
           'rad', 'tax', 'ptratio', 'b', 'lstat', 'medv']

df = pd.read_csv('4) house Prediction Data Set.csv', header=None, names=columns, sep=r'\s+')
print(df.head())
print(df.shape)
print(df.isnull().sum())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Features (X) and target (Y)
X = df.drop('medv', axis=1)
y = df['medv']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"R-squared: {r2:.4f}")
print(f"Mean Squared Error: {mse:.4f}")

# Show coefficients
coefficients = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
print(coefficients)