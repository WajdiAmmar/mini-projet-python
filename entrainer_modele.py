"""Étape 4 (préparation) - Entraîne le modèle retenu et l'enregistre.

Modèle retenu : régression logistique, jeu A (profil + 1er semestre).
Lit ./output/dataset_propre.csv et écrit ./output/modele/modele_risque.joblib
Lancer depuis le dossier du projet :  python entrainer_modele.py
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import risque

RAPPEL_VISE = 0.85  # on veut détecter au moins 85 % des abandons (limite les faux négatifs)

df = pd.read_csv("./output/dataset_propre.csv")
y = (df.cible == "Dropout").astype(int).values  # 1 = abandon, 0 = pas d'abandon
X = risque.preparer(df)

# Seuil d'alerte : le plus élevé qui détecte au moins 85 % des abandons.
# Il est calculé par validation croisée, donc sur des étudiants que le modèle n'a pas vus.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
proba = cross_val_predict(risque.construire(), X, y, cv=cv, method="predict_proba")[:, 1]
seuil = 0.01
for s in np.arange(0.95, 0.0, -0.01):
    if recall_score(y, proba >= s) >= RAPPEL_VISE:
        seuil = round(float(s), 2)
        break

# Entraînement final sur tous les étudiants, puis enregistrement
pipe = risque.construire().fit(X, y)
x_transforme = risque.dense(pipe.named_steps["prep"].transform(X))
modele = {"pipeline": pipe,
          "seuil_alerte": seuil,
          "moyennes": x_transforme.mean(axis=0),  # étudiant moyen, pour expliquer les écarts
          "variables": risque.variable_de_chaque_colonne(pipe)}
os.makedirs(os.path.dirname(risque.CHEMIN_MODELE), exist_ok=True)
joblib.dump(modele, risque.CHEMIN_MODELE)

# ------------------------------------------------------------------ Résumé à l'écran
print(f"Modèle entraîné sur {len(df)} étudiants ({len(risque.COLONNES)} variables).")
print(f"Seuil d'alerte (détecte au moins {RAPPEL_VISE:.0%} des abandons) : {seuil}")
print(f"Seuil de risque élevé : {risque.SEUIL_ELEVE}")
print(f"Modèle enregistré dans : {risque.CHEMIN_MODELE}")

niveau = np.where(proba < seuil, "Faible", np.where(proba < risque.SEUIL_ELEVE, "Moyen", "Élevé"))
t = (pd.DataFrame({"niveau": niveau, "abandon": y}).groupby("niveau").abandon
     .agg(["size", "mean"]).reindex(["Faible", "Moyen", "Élevé"]))
t.columns = ["étudiants", "part d'abandons réels"]
print("\nVérification sur tous les étudiants (probabilités de validation croisée) :")
print(t.round(3))

# Exemple : prédiction et explication pour le premier étudiant du fichier
p, niv = risque.predire(modele, df.iloc[[0]])
print(f"\nExemple, {df.id_anonyme.iloc[0]} (situation réelle : {df.cible.iloc[0]}) :")
print(f"probabilité d'abandon {p[0]:.0%} -> risque {niv[0]}")
print("Facteurs principaux (+ augmente le risque, - le diminue) :")
print(risque.expliquer(modele, df.iloc[[0]]).head(5).round(2).to_string())