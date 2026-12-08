"""Outils communs au modèle retenu : variables, préparation, prédiction et explication.

Modèle retenu : régression logistique, jeu A (profil + 1er semestre).
Utilisé par entrainer_modele.py (entraînement) et par l'application (Étape 4).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CHEMIN_MODELE = "./output/modele/modele_risque.joblib"
SEUIL_ELEVE = 0.60  # au-dessus de cette probabilité : risque élevé

PROFIL = ["etat_civil", "sexe", "age_inscription", "deplace", "diplome_precedent",
          "note_diplome_precedent", "note_admission", "mode_candidature", "ordre_candidature",
          "filiere", "regime_cours", "qualif_mere", "qualif_pere", "profession_mere",
          "profession_pere", "debiteur", "frais_a_jour", "boursier"]
S1 = ["s1_creditees", "s1_inscrites", "s1_evaluations", "s1_validees", "s1_moyenne",
      "s1_sans_eval", "s1_taux_reussite"]
COLONNES = PROFIL + S1
# Colonnes dont les valeurs sont des codes (étiquettes) et non des quantités
CODES = ["etat_civil", "diplome_precedent", "mode_candidature", "filiere", "qualif_mere",
         "qualif_pere", "profession_mere", "profession_pere"]
# Noms affichés dans l'explication. Toutes les variables du 1er semestre sont regroupées en un
# seul facteur : elles sont très liées entre elles (unités suivies, validées, moyenne...), donc
# leurs effets séparés seraient trompeurs (l'un monte, l'autre compense).
NOMS = {"etat_civil": "État civil", "sexe": "Sexe", "age_inscription": "Âge à l'inscription",
        "deplace": "Étudiant déplacé", "diplome_precedent": "Diplôme précédent",
        "note_diplome_precedent": "Note du diplôme précédent", "note_admission": "Note d'admission",
        "mode_candidature": "Mode de candidature", "ordre_candidature": "Rang du vœu",
        "filiere": "Filière", "regime_cours": "Cours de jour ou du soir",
        "qualif_mere": "Études de la mère", "qualif_pere": "Études du père",
        "profession_mere": "Profession de la mère", "profession_pere": "Profession du père",
        "debiteur": "Dettes envers l'établissement", "frais_a_jour": "Frais de scolarité à jour",
        "boursier": "Boursier"}
FACTEUR_S1 = "Résultats du 1er semestre"


def preparer(df):
    """Ajoute le taux de réussite du 1er semestre (unités validées / unités suivies, 0 si aucune)
    et garde uniquement les colonnes utilisées par le modèle."""
    df = df.copy()
    df["s1_taux_reussite"] = (df["s1_validees"] / df["s1_inscrites"].replace(0, np.nan)).fillna(0)
    return df[COLONNES]


def construire():
    """Codes -> colonnes oui/non ; nombres -> mis à la même échelle ; puis la régression logistique."""
    prep = ColumnTransformer([
        ("codes", OneHotEncoder(handle_unknown="ignore"), CODES),
        ("nombres", StandardScaler(), [c for c in COLONNES if c not in CODES])])
    return Pipeline([("prep", prep), ("modele", LogisticRegression(max_iter=1000))])


def dense(x):
    """Transforme le résultat du prétraitement en tableau ordinaire."""
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def variable_de_chaque_colonne(pipe):
    """Pour chaque colonne produite par le prétraitement, la variable d'origine
    (une variable à codes devient plusieurs colonnes oui/non : on les regroupe ensuite)."""
    resultat = []
    for nom in pipe.named_steps["prep"].get_feature_names_out():
        nom = nom.split("__", 1)[1]  # enlève le préfixe "codes__" ou "nombres__"
        resultat.append(next((c for c in CODES if nom.startswith(c + "_")), nom))
    return resultat


def charger():
    return joblib.load(CHEMIN_MODELE)


def predire(modele, df):
    """Probabilité d'abandon et niveau de risque de chaque étudiant de df
    (df a les mêmes colonnes que dataset_propre.csv)."""
    proba = modele["pipeline"].predict_proba(preparer(df))[:, 1]
    niveau = np.where(proba < modele["seuil_alerte"], "Faible",
                      np.where(proba < SEUIL_ELEVE, "Moyen", "Élevé"))
    return proba, niveau


def expliquer(modele, ligne):
    """Facteurs qui pèsent sur le risque d'un étudiant (ligne = tableau d'une seule ligne).
    Valeur > 0 : augmente le risque ; < 0 : le diminue, par rapport à un étudiant moyen.
    Triés du plus important au moins important."""
    pipe = modele["pipeline"]
    x = dense(pipe.named_steps["prep"].transform(preparer(ligne)))[0]
    contributions = (x - modele["moyennes"]) * pipe.named_steps["modele"].coef_[0]
    noms = [FACTEUR_S1 if v.startswith("s1_") else NOMS.get(v, v) for v in modele["variables"]]
    par_facteur = pd.Series(contributions).groupby(noms).sum()
    return par_facteur.sort_values(key=abs, ascending=False)