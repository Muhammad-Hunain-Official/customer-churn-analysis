import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Customer-Churn.csv")

print(df.head())
print(df.info())
print(df.describe())

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("Duplicate Customer IDs:", df["customerID"].duplicated().sum())

df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

print(df[["SeniorCitizen", "customerID"]].head(30))

plt.figure(figsize=(5, 4))
ax = sns.countplot(data=df, x="Churn")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Customer Churn Distribution")
plt.savefig("Count_Churn.png", dpi=300)
plt.show()

gb = df.groupby("Churn").size()

plt.figure(figsize=(5, 5))
plt.pie(gb, labels=gb.index, autopct="%1.1f%%", startangle=90)
plt.title("Customer Churn Percentage")
plt.savefig("Churn_Pie.png", dpi=300)
plt.show()

plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df, x="gender", hue="Churn")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Churn by Gender")
plt.savefig("Gender_Churn.png", dpi=300)
plt.show()

plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df, x="SeniorCitizen", hue="Churn")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Churn by Senior Citizen")
plt.savefig("SeniorCitizen_Churn.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 4))
sns.histplot(data=df, x="tenure", bins=30, hue="Churn")
plt.title("Tenure Distribution")
plt.savefig("Tenure_Histogram.png", dpi=300)
plt.show()

plt.figure(figsize=(7, 4))
ax = sns.countplot(data=df, x="Contract", hue="Churn")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Churn by Contract Type")
plt.savefig("Contract_Churn.png", dpi=300)
plt.show()

columns = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))

for ax, col in zip(axes.flat, columns):
    sns.countplot(data=df, x=col, hue="Churn", ax=ax)

    ax.set_title(col, fontsize=11)

    for container in ax.containers:
        ax.bar_label(container, fontsize=7)

plt.tight_layout()
plt.savefig("Service_Features_Churn.png", dpi=300)
plt.show()