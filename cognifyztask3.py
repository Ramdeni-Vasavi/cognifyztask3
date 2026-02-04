import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("/Users/ramdenivasavi/Desktop/cognifyz/zomato.csv")


data = data[['Cuisines', 'Average Cost for two', 'Aggregate rating', 'Votes']]


data.dropna(inplace=True)


label_encoder = LabelEncoder()
data['Cuisine_Label'] = label_encoder.fit_transform(data['Cuisines'])


X = data[['Average Cost for two', 'Aggregate rating', 'Votes']]
y = data['Cuisine_Label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

sample_input = [[800, 4.2, 500]]  
prediction = model.predict(sample_input)

predicted_cuisine = label_encoder.inverse_transform(prediction)
print("\nPredicted Cuisine:", predicted_cuisine[0])
