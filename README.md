# Machine-Learing
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("weather.csv")

# Drop duplicates
df = df.drop_duplicates()

# Remove rows with too many missing values
df = df.dropna(thresh=len(df.columns) - 2)

# Fill remaining missing values
df = df.fillna(df.mean(numeric_only=True))

# Remove outliers (Z-score)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
df = df[(np.abs((df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()) < 3).all(axis=1)]

# Encode categorical columns
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].astype('category').cat.codes

# Target and features
y = df["Temperature"]
X = df.drop("Temperature", axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# Sample prediction
sample = X_test.iloc[0:1]
sample_scaled = scaler.transform(sample)
print("Actual:", y_test.iloc[0])
print("Predicted:", model.predict(sample_scaled)[0])
