import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
import pickle

# Load your dataset
data = pd.read_csv("hour.csv")

# Basic data check
print("✅ Dataset Loaded! Shape:", data.shape)

# Use main numeric features (you can adjust this)
X = data[['temp', 'atemp', 'hum', 'windspeed']]
y = data['cnt']  # total count of rentals

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Lasso Regression Model
model = Lasso(alpha=0.1)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
mse = mean_squared_error(y_test, preds)
print("✅ Model trained successfully! MSE:", mse)

# Save the model
with open("lasso_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as lasso_model.pkl in current folder.")
