# ================================
# 📦 IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import joblib

# ================================
# 📂 LOAD DATA
# ================================
df = pd.read_csv("C:/Users/Sarthak/OneDrive/Documents/DATASET.csv")

print("First 5 rows:")
print(df.head())

# ================================
# 📊 DATA OVERVIEW
# ================================
print("\nInfo:")
print(df.info())

print("\nDescribe:")
print(df.describe())

# ================================
# 🧹 DATA CLEANING
# ================================
print("\nMissing Values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)

# ================================
# 📊 EDA
# ================================
plt.figure()
sns.histplot(df["EXPENDITURE_OCCURED_LAKHS"], kde=True)
plt.title("Expenditure Distribution")
plt.show()

# ================================
# 📦 OUTLIER ANALYSIS
# ================================
plt.figure()
sns.boxplot(y=df["EXPENDITURE_OCCURED_LAKHS"])
plt.title("Outliers in Expenditure")
plt.show()

# ================================
# 🔥 CORRELATION HEATMAP
# ================================
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="inferno")
plt.title("Correlation Heatmap")
plt.show()

# ================================
# 📏 IQR TESTING
# ================================
print("\nIQR Outlier Summary:")
for col in df.select_dtypes(include=["int64", "float64"]).columns:
    Q1 = np.percentile(df[col], 25)
    Q3 = np.percentile(df[col], 75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: {len(outliers)} outliers")

# ================================
# 🧠 FEATURE ENGINEERING
# ================================
df_encoded = pd.get_dummies(df, columns=["STATE_NAME", "PMGSY_SCHEME"], drop_first=True)

X = df_encoded.drop(columns=["EXPENDITURE_OCCURED_LAKHS", "DISTRICT_NAME"])
y = df_encoded["EXPENDITURE_OCCURED_LAKHS"]

# ================================
# ✂️ TRAIN TEST SPLIT
# ================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ================================
# 🤖 MODEL TRAINING
# ================================
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ================================
# 🔮 PREDICTIONS
# ================================
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

# ================================
# 📊 EVALUATION
# ================================
print("\nModel Performance:")

print("Linear Regression R2:", r2_score(y_test, y_pred_lr))
print("Random Forest R2:", r2_score(y_test, y_pred_rf))

print("Random Forest RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))

# ================================
# 📈 ACTUAL VS PREDICTED
# ================================
plt.figure()
plt.scatter(y_test, y_pred_rf, alpha=0.6)

plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red')

plt.xlabel("Actual Cost")
plt.ylabel("Predicted Cost")
plt.title("Actual vs Predicted (Random Forest)")
plt.show()

# ================================
# 🔥 FEATURE IMPORTANCE

importance = pd.Series(rf.feature_importances_, index=X.columns)

plt.figure()
importance.nlargest(10).plot(kind='barh')
plt.title("Top Features Affecting Cost")
plt.show()


# 📊 VISUALIZATIONS


# 1️⃣ State-wise Expenditure
plt.figure()
df.groupby("STATE_NAME")["EXPENDITURE_OCCURED_LAKHS"].sum().sort_values(ascending=False).plot(kind="bar")
plt.title("State-wise Expenditure")
plt.show()

# 2️⃣ Cost vs Road Length
plt.figure()
sns.scatterplot(x="LENGTH_OF_ROAD_WORK_COMPLETED_KM",
                y="EXPENDITURE_OCCURED_LAKHS",
                data=df)
plt.title("Cost vs Road Length")
plt.show()

# 3️⃣ Sanctioned vs Completed Length
plt.figure()
sns.scatterplot(x="LENGTH_OF_ROAD_WORK_SANCTIONED_KM",
                y="LENGTH_OF_ROAD_WORK_COMPLETED_KM",
                data=df)
plt.title("Sanctioned vs Completed Length")
plt.show()

# 4️⃣ Scheme Distribution
plt.figure()
df["PMGSY_SCHEME"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Scheme Distribution")
plt.show()

# 5️⃣ Top Districts by Spending
plt.figure()
df.groupby("DISTRICT_NAME")["EXPENDITURE_OCCURED_LAKHS"].sum().nlargest(10).plot(kind="bar")
plt.title("Top Districts by Spending")
plt.show()

# ================================
# 💾 SAVE MODEL
# ================================
joblib.dump(rf, "model.pkl")

print("\n✅ Model saved as model.pkl")


plt.xlabel('Total Bill')