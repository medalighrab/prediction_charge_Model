# CREE UN FICHIER : C:\Users\DELL\Desktop\dev\MODEL.IA\train_model.py

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

data = {
    'task_duration': [10, 20, 30, 40, 50, 60],
    'task_status': [1, 2, 1, 3, 2, 1],  # 1=IN_PROGRESS, 2=DONE, 3=BLOCKED
    'blocked_duration': [2, 1, 3, 5, 2, 0],
    'project_duration': [100, 120, 140, 160, 180, 200],
    'days_to_finish': [90, 95, 100, 110, 115, 120]  # cible
}

# Créer DataFrame
df = pd.DataFrame(data)

# Features (X) et Target (y)
X = df[['task_duration', 'task_status', 'blocked_duration', 'project_duration']]
y = df['days_to_finish']

# Créer et entraîner le modèle
model = LinearRegression()
model.fit(X, y)

# Sauvegarder le modèle dans un fichier
joblib.dump(model, 'ton_modele_trained.pkl')

print("✅ Modèle entraîné et sauvegardé dans 'ton_modele_trained.pkl'")
