"""Étape 3 - Modélisation prédictive du risque d'abandon.

Lit ./output/dataset_propre.csv (produit par nettoyage.py).
Rien ne s'affiche à l'écran : tout est enregistré dans ./output/modele/ :
  - resultats_modeles.txt (tableaux de comparaison et résultats)
  - matrice_confusion.png et importance_variables.png
Lancer depuis le dossier du projet :  python modele.py

Deux jeux de colonnes sont comparés :
  A = profil + 1er semestre   (détection précoce)
  B = profil + 1er et 2e semestre   (plus précis, mais plus tard)
Les résultats sont une aide à la décision, jamais une décision automatique.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les graphiques sont seulement enregistrés
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = "./output/modele"
os.makedirs(OUT, exist_ok=True)
sys.stdout = open(f"{OUT}/resultats_modeles.txt", "w", encoding="utf-8")  # chaque print va dans ce fichier

RAPPEL_VISE = 0.85   # on veut détecter au moins 85 % des abandons (limite les faux négatifs)
SEUIL_ELEVE = 0.60   # au-dessus de cette probabilité : risque élevé


def titre(texte):
    print("\n" + "=" * 75 + f"\n{texte}\n" + "=" * 75)


# ------------------------------------------------------------------ Données
df = pd.read_csv("./output/dataset_propre.csv")
y = (df.cible == "Dropout").astype(int)  # 1 = abandon, 0 = pas d'abandon
for s in ("s1", "s2"):  # taux de réussite = unités validées / unités suivies (0 si aucune unité)
    df[f"{s}_taux_reussite"] = (df[f"{s}_validees"] / df[f"{s}_inscrites"].replace(0, np.nan)).fillna(0)

PROFIL = ["etat_civil", "sexe", "age_inscription", "deplace", "diplome_precedent",
          "note_diplome_precedent", "note_admission", "mode_candidature", "ordre_candidature",
          "filiere", "regime_cours", "qualif_mere", "qualif_pere", "profession_mere",
          "profession_pere", "debiteur", "frais_a_jour", "boursier"]
S1 = ["s1_creditees", "s1_inscrites", "s1_evaluations", "s1_validees", "s1_moyenne",
      "s1_sans_eval", "s1_taux_reussite"]
S2 = [c.replace("s1_", "s2_") for c in S1]
JEUX = {"Modèle A : profil + 1er semestre": PROFIL + S1,
        "Modèle B : profil + 1er et 2e semestre": PROFIL + S1 + S2}
# Colonnes dont les valeurs sont des codes (étiquettes) et non des quantités
CODES = ["etat_civil", "diplome_precedent", "mode_candidature", "filiere", "qualif_mere",
         "qualif_pere", "profession_mere", "profession_pere"]

# 80 % des étudiants pour entraîner, 20 % gardés de côté pour le test final (même part d'abandons)
idx_train, idx_test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)
y_tr, y_te = y.loc[idx_train].values, y.loc[idx_test].values


# ------------------------------------------------------------------ Outils
def modeles():
    return {
        "Régression logistique": LogisticRegression(max_iter=1000),
        "Arbre de décision": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                  random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def construire(colonnes, modele):
    """Codes -> colonnes oui/non ; nombres -> mis à la même échelle ; puis le modèle."""
    prep = ColumnTransformer([
        ("codes", OneHotEncoder(handle_unknown="ignore"), [c for c in colonnes if c in CODES]),
        ("nombres", StandardScaler(), [c for c in colonnes if c not in CODES])])
    return Pipeline([("prep", prep), ("modele", modele)])


def choisir_seuil(y_vrai, proba):
    """Seuil le plus élevé qui détecte au moins RAPPEL_VISE des abandons."""
    for seuil in np.arange(0.95, 0.0, -0.01):
        if recall_score(y_vrai, proba >= seuil) >= RAPPEL_VISE:
            return round(float(seuil), 2)
    return 0.01


def metriques(y_vrai, proba, seuil):
    pred = proba >= seuil
    tn, fp, fn, tp = confusion_matrix(y_vrai, pred).ravel()
    return {"rappel": recall_score(y_vrai, pred),
            "précision": precision_score(y_vrai, pred, zero_division=0),
            "F1": f1_score(y_vrai, pred),
            "abandons manqués (FN)": fn, "fausses alertes (FP)": fp}


def lisible(colonne):
    return colonne.replace("s1_", "S1 ").replace("s2_", "S2 ").replace("_", " ")


# ------------------------------------------------------------------ Comparaison des modèles
titre("COMMENT LIRE LES RÉSULTATS")
print("Cible : abandon (1) ou pas d'abandon (0). Le modèle donne une probabilité d'abandon.\n"
      f"Seuil d'alerte : choisi pour détecter au moins {RAPPEL_VISE:.0%} des abandons (rappel).\n"
      "  rappel    = part des vrais abandons détectés (plus c'est haut, moins de faux négatifs)\n"
      "  précision = part des alertes qui sont de vrais abandons\n"
      "  FN = abandons manqués (l'erreur la plus grave) ; FP = fausses alertes\n"
      "  AUC = capacité à classer du moins risqué au plus risqué (0,5 = hasard, 1 = parfait)\n"
      "Tableau : calculé par validation croisée (5 parties) sur les 80 % d'entraînement.\n"
      "Test final : le meilleur modèle est essayé une seule fois sur les 20 % mis de côté.")
print(f"\nÉtudiants : {len(idx_train)} pour l'entraînement, {len(idx_test)} pour le test. "
      f"Part d'abandons : {y.mean():.1%}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
bilan = []  # un élément par jeu de colonnes, pour les graphiques

for nom_jeu, colonnes in JEUX.items():
    titre(f"{nom_jeu}  ({len(colonnes)} variables)")
    X_tr, X_te = df.loc[idx_train, colonnes], df.loc[idx_test, colonnes]

    lignes = []
    for nom, modele in modeles().items():
        proba = cross_val_predict(construire(colonnes, modele), X_tr, y_tr, cv=cv,
                                  method="predict_proba")[:, 1]
        seuil = choisir_seuil(y_tr, proba)
        lignes.append({"modèle": nom, "AUC": roc_auc_score(y_tr, proba), "seuil": seuil,
                       **metriques(y_tr, proba, seuil)})
    tableau = pd.DataFrame(lignes).round(3)
    print("Comparaison (validation croisée) :")
    print(tableau.to_string(index=False))

    # Le meilleur modèle (AUC la plus haute) est essayé sur le test final
    meilleur = tableau.loc[tableau["AUC"].idxmax()]
    nom_m, seuil = meilleur["modèle"], meilleur["seuil"]
    pipe = construire(colonnes, modeles()[nom_m]).fit(X_tr, y_tr)
    p_te = pipe.predict_proba(X_te)[:, 1]
    print(f"\nMeilleur modèle : {nom_m} | seuil d'alerte : {seuil}")
    print(f"\nTest final ({len(idx_test)} étudiants jamais vus) :")
    print(f"AUC : {roc_auc_score(y_te, p_te):.3f}")
    print(pd.Series(metriques(y_te, p_te, seuil)).round(3).to_string())

    # Niveaux de risque : faible / moyen / élevé
    niveau = np.where(p_te < seuil, "Faible", np.where(p_te < SEUIL_ELEVE, "Moyen", "Élevé"))
    t = (pd.DataFrame({"niveau": niveau, "abandon": y_te}).groupby("niveau").abandon
         .agg(["size", "mean"]).reindex(["Faible", "Moyen", "Élevé"]))
    t.columns = ["étudiants", "part d'abandons réels"]
    print(f"\nNiveaux de risque (faible < {seuil} ; moyen < {SEUIL_ELEVE} ; élevé ensuite) :")
    print(t.round(3))

    # Variables qui comptent le plus pour ce modèle (on mélange une variable et on mesure la perte)
    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=42)
    imp = pd.Series(imp.importances_mean, index=colonnes).sort_values(ascending=False).head(10)
    print("\nLes 10 variables les plus importantes (perte d'AUC si on les mélange) :")
    print(imp.round(3).to_string())

    bilan.append((nom_jeu, nom_m, confusion_matrix(y_te, p_te >= seuil), imp))

# ------------------------------------------------------------------ Graphiques (2)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nom_jeu, nom_m, cm, _) in zip(axes, bilan):
    ConfusionMatrixDisplay(cm, display_labels=["Pas d'abandon", "Abandon"]).plot(
        ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"{nom_jeu.split(' : ')[0]} - {nom_m}", fontsize=10)
    ax.set_xlabel("Prédit par le modèle")
    ax.set_ylabel("Réalité")
fig.suptitle("Résultats sur le test final (en bas à gauche : abandons manqués)", fontweight="bold")
plt.savefig(f"{OUT}/matrice_confusion.png", bbox_inches="tight", dpi=130)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (nom_jeu, nom_m, _, imp) in zip(axes, bilan):
    imp = imp.iloc[::-1]
    ax.barh([lisible(c) for c in imp.index], imp.values, color="#2E86AB")
    ax.set_title(f"{nom_jeu.split(' : ')[0]} - {nom_m}", fontsize=10)
    ax.set_xlabel("Perte d'AUC si la variable est mélangée")
fig.suptitle("Variables les plus importantes pour la prédiction", fontweight="bold")
plt.savefig(f"{OUT}/importance_variables.png", bbox_inches="tight", dpi=130)
plt.close()

print("\nRappel : ces résultats aident à repérer les étudiants à risque. Ils ne constituent pas "
      "une décision automatique concernant l'étudiant.")
sys.stdout.close()
sys.stdout = sys.__stdout__
print(f"Terminé : résultats dans {OUT}/")