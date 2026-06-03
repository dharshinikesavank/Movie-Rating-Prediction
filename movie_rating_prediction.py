import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("IMDb Movies India.csv", encoding='latin1')

# Display first 5 rows
print(df.head())

# Remove missing values
df = df.dropna()

# Convert text columns into numbers
label_encoder = LabelEncoder()

df['Genre'] = label_encoder.fit_transform(df['Genre'])
df['Director'] = label_encoder.fit_transform(df['Director'])
df['Actor 1'] = label_encoder.fit_transform(df['Actor 1'])

# Features and target
X = df[['Genre', 'Director', 'Actor 1']]
y = df['Rating']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestRegressor()

# Train model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy check
error = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", error)

# Example prediction
sample = pd.DataFrame([[1, 2, 3]], columns=['Genre', 'Director', 'Actor 1'])

predicted_rating = model.predict(sample)

print("Predicted Rating:", predicted_rating)