import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle
df = pd.read_csv("fertilizer_recommendation_dataset.csv")
soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()
fertilizer_encoder = LabelEncoder()
df['Soil'] = soil_encoder.fit_transform(df['Soil'])
df['Crop'] = crop_encoder.fit_transform(df['Crop'])
df['Fertilizer'] = fertilizer_encoder.fit_transform(df['Fertilizer'])
X = df.drop(columns=['Fertilizer', 'Remark'])
y = df['Fertilizer']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model trained with accuracy: {accuracy * 100:.2f}%")
data_to_save = {
    "model": model,
    "soil_encoder": soil_encoder,
    "crop_encoder": crop_encoder,
    "fertilizer_encoder": fertilizer_encoder
}
with open("fertilizer_model_full.pkl", "wb") as f:
    pickle.dump(data_to_save, f)
print("🎉 Model and encoders saved together as fertilizer_model_full.pkl")
