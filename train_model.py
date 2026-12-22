import pandas as pd 
import numpy as np
import joblib

#Load files
X=pd.read_csv("X_train_2025.csv")
y=pd.read_csv("y_train_2025.csv")
print("X shape:", X.shape)
print("y shape:", y.shape)

#combine both

data=pd.concat([X,y], axis=1)

print("Combined shape:", data.shape)
print(data.head())


#check missing values
print("Missing values in each column:")
print(data.isnull().sum())

#remove columns with more than 70% missing values
threshold=0.7 * len(data)
data=data.dropna(thresh=threshold, axis=1)
print("Shape after dropping high-missing columns:", data.shape)

print(data.columns.tolist())
#selecting important ICU features

selected_columns = [
'Age','Gender','Weight',
'SAPS-I','SOFA',
'GCS_lowest',
'HR_highest','NISysABP_lowest','NIMAP_lowest',
'Temp_highest',
'PaO2_last','PaCO2_last','pH_last','HCO3_last',
'Creatinine_last','BUN_last',
'Na_last','K_last',
'WBC_last','Platelets_last','HCT_last',
'Glucose_highest',
'In-hospital_death'
]
data=data[selected_columns]

print("Shape after selecting required columns:",data.shape)
print(data.head())

#check missing
print(data.isnull().sum())


print(data['Gender'].unique())
data['Gender']=data['Gender'].fillna(data['Gender'].mode()[0])

print(data.isnull().sum())

#Handle categorial variables- Encoding

data=pd.get_dummies(data, drop_first=True)

#to remove NaN values
print("Remaining missing values:")
print(data.isnull().sum().sum())

#Separate Features and Target

X=data.drop('In-hospital_death', axis=1)
y=data['In-hospital_death']

feature_names = X.columns.tolist()

#split Dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#imputer
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

#Scaling 
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(y.value_counts())
print(y.value_counts(normalize=True))

# Train the Model and balance the imbalanced dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, roc_auc_score
model = LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

#Random Forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

#create model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)
#Train model
model.fit(X_train, y_train)

#Evaluate
print("Train Accuracy:", model.score(X_train, y_train))
print("Test Accuracy:", model.score(X_test, y_test))


#Tells you which vitals influence the critical condition

importance = model.feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print(feature_importance_df.head(10))

features_name = X.columns.tolist()

joblib.dump(model, "icu_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(imputer, "imputer.pkl")
joblib.dump(feature_names, "feature_names.pkl")

print("Model,scaler,imputer and feature names saved successfully!")
