# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# %%
import pandas as pd
file_path = "afcon_2025_2026_dataset.csv"
df = pd.read_csv("afcon_2025_2026_dataset.csv", on_bad_lines='skip')
df.head()


# %%
def outcome_label(score):
    try:
        team1_goals, team2_goals = map(int, score.split(" - "))
        if team1_goals > team2_goals:
            return "Win"
        elif team1_goals < team2_goals:
            return "Loss"
        else:
            return "Draw"
    except:
        return np.nan  

df['Outcome'] = df['Score (Team1 - Team2)'].apply(outcome_label)
initial_rows = df.shape[0]
df = df.dropna(subset=['Outcome'])
print(f"Dropped {initial_rows - df.shape[0]} rows due to invalid scores")
df['Outcome'].value_counts()



# %%
# %%
df['Date'] = pd.to_datetime(df['Date'])
df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
features = ['Team1', 'Team2', 'Venue', 'City', 'Day', 'Month', 'Attendance']
X = pd.get_dummies(df[features], drop_first=True)
le = LabelEncoder()
y = le.fit_transform(df['Outcome'])
X.shape, y.shape


# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
# %%
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)



# %%
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
# %%
importances = rf.feature_importances_
feature_names = X.columns

indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
sns.barplot(x=importances[indices], y=feature_names[indices])
plt.title("Random Forest Feature Importance")
plt.show()


