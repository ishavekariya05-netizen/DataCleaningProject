# =========================================
# DATA CLEANING & VISUALIZATION PROJECT
# =========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================================
# CREATE FOLDER FOR GRAPHS
# =========================================

if not os.path.exists("graphs"):
    os.makedirs("graphs")

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("dataset.csv")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

# =========================================
# BASIC DATASET INFORMATION
# =========================================

print("\n===== DATASET INFO =====")
print(df.info())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# =========================================
# HANDLE MISSING VALUES
# =========================================

# Fill numeric missing values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fill text missing values
df.fillna("Unknown", inplace=True)

print("\n===== AFTER CLEANING MISSING VALUES =====")
print(df.isnull().sum())

# =========================================
# REMOVE DUPLICATES
# =========================================

print("\n===== DUPLICATE VALUES =====")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("\nDuplicates removed successfully!")

# =========================================
# STATISTICAL SUMMARY
# =========================================

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# =========================================
# BAR CHART
# =========================================

plt.figure(figsize=(8,5))

# First categorical column
cat_col = df.select_dtypes(include='object').columns[0]

df[cat_col].value_counts().plot(kind='bar')

plt.title("Category Count")
plt.xlabel(cat_col)
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("graphs/bar_chart.png")

plt.show()

# =========================================
# PIE CHART
# =========================================

plt.figure(figsize=(7,7))

df[cat_col].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Category Distribution")

plt.ylabel("")

plt.tight_layout()

plt.savefig("graphs/pie_chart.png")

plt.show()

# =========================================
# HISTOGRAM
# =========================================

# First numeric column
num_col = df.select_dtypes(include=np.number).columns[0]

plt.figure(figsize=(8,5))

plt.hist(df[num_col], bins=20)

plt.title(f"Distribution of {num_col}")

plt.xlabel(num_col)

plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("graphs/histogram.png")

plt.show()

# =========================================
# BOXPLOT
# =========================================

plt.figure(figsize=(8,5))

sns.boxplot(x=df[num_col])

plt.title(f"Boxplot of {num_col}")

plt.tight_layout()

plt.savefig("graphs/boxplot.png")

plt.show()

# =========================================
# HEATMAP
# =========================================

plt.figure(figsize=(10,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("graphs/heatmap.png")

plt.show()

# =========================================
# SAVE CLEANED DATA
# =========================================

df.to_csv("cleaned_data.csv", index=False)

print("\n===== CLEANED DATA SAVED =====")

print("\n===== PROJECT COMPLETED SUCCESSFULLY =====")