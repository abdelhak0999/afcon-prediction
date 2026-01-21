# AFCON Match Outcome Predictor

This Python project predicts AFCON 2025-2026 football match results (Win, Draw, or Loss) using a **Random Forest classifier**. It takes historical match data including teams, venue, date, and attendance, and predicts the outcome for each match.

---

## Features

- Handles Win/Draw/Loss classification from match scores
- Extracts date features (day and month)
- Uses one-hot encoding for categorical variables (teams, venue, city)
- Trains a Random Forest model
- Evaluates predictions with accuracy, confusion matrix, and classification report
- Visualizes feature importance

---

## Requirements

- Python 3.8+  
- pandas  
- numpy  
- scikit-learn  
- matplotlib  
- seaborn  

Install dependencies using:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
