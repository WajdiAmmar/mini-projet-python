"""Étape 2 - Analyse exploratoire et visualisation.

Lit ./output/dataset_propre.csv (produit par nettoyage.py).
Rien ne s'affiche à l'écran : tout est enregistré dans ./output/analyse/ :
  - resultats_analyse.txt (tous les tableaux et résultats)
  - figures/*.png (4 graphiques)
Lancer depuis le dossier du projet :  python analyse.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les graphiques sont seulement enregistrés
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

import collecte  # pour les libellés (noms des filières, Oui/Non, Homme/Femme)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid")
ROUGE, BLEU = "#C0392B", "#2E86AB"

OUT = "./output/analyse"
os.makedirs(f"{OUT}/figures", exist_ok=True)
sys.stdout = open(f"{OUT}/resultats_analyse.txt", "w", encoding="utf-8")  # chaque print va dans ce fichier


def sauver(nom):
    """Enregistre le graphique courant dans output/analyse/figures."""
    plt.savefig(f"{OUT}/figures/{nom}.png", bbox_inches="tight", dpi=130)
    plt.close()


def titre(texte):
    print("\n" + "=" * 75 + f"\n{texte}\n" + "=" * 75)


# ------------------------------------------------------------------ Préparation
SITUATION = {"Dropout": "Abandon", "Enrolled": "Encore inscrit", "Graduate": "Diplômé"}
ORDRE = ["Abandon", "Encore inscrit", "Diplômé"]

df = pd.read_csv("./output/dataset_propre.csv")
df["situation"] = df.cible.map(SITUATION)  # situation de l'étudiant, en français
df["abandon"] = (df.cible == "Dropout").astype(int)  # 1 = abandon, 0 = pas d'abandon
for s in ("s1", "s2"):
    insc = df[f"{s}_inscrites"].replace(0, np.nan)  # sans unité inscrite : taux non calculable
    df[f"{s}_taux_reussite"] = df[f"{s}_validees"] / insc      # unités validées / unités suivies
    df[f"{s}_taux_sans_eval"] = df[f"{s}_sans_eval"] / insc    # remplace l'ASSIDUITÉ
    df[f"{s}_eval_par_unite"] = df[f"{s}_evaluations"] / insc  # remplace l'ENGAGEMENT

COLS_NUM = ["age_inscription", "note_diplome_precedent", "note_admission", "s1_inscrites",
            "s1_validees", "s1_moyenne", "s2_inscrites", "s2_validees", "s2_moyenne"]
BINAIRES = ["sexe", "deplace", "regime_cours", "debiteur", "frais_a_jour", "boursier"]


def taux_abandon(groupe):
    """Taux d'abandon (%) et nombre d'étudiants pour chaque groupe."""
    g = df.groupby(groupe, observed=True).abandon.agg(["mean", "size"])
    return pd.DataFrame({"abandon_%": (g["mean"] * 100).round(1), "effectif": g["size"]})


# ------------------------------------------------------------------ 1. Indicateurs statistiques
titre("1. INDICATEURS STATISTIQUES")
print(f"{len(df)} étudiants. Taux d'abandon global : {df.abandon.mean():.1%}\n")
print("Répartition des étudiants selon leur situation (%) :")
print((df.situation.value_counts(normalize=True) * 100).round(1).to_string())
print("\nVariables numériques :")
print(df[COLS_NUM].describe().T[["mean", "std", "min", "50%", "max"]]
      .rename(columns={"mean": "moyenne", "std": "écart-type", "50%": "médiane"}).round(2))
print("\nVariables 0/1 : pourcentage de '1' (sexe : homme ; régime : jour ; autres : oui)")
print((df[BINAIRES].mean() * 100).round(1).to_string())

# ------------------------------------------------------------------ 2. Profils
titre("2. PROFILS DES ÉTUDIANTS SELON LEUR SITUATION ACADÉMIQUE")
print("Profil moyen de chaque groupe (variables 0/1 : proportion) :")
print(df.groupby("situation")[COLS_NUM + BINAIRES].mean().T[ORDRE].round(2))

TRANCHE_AGE = pd.cut(df.age_inscription, [0, 19, 22, 25, 30, 100],
                     labels=["≤ 19", "20-22", "23-25", "26-30", "> 30"])
TRANCHE_VALID = {s: pd.cut(df[f"{s}_validees"], [-1, 0, 2, 4, 6, 100],
                           labels=["0", "1-2", "3-4", "5-6", "7 et +"]) for s in ("s1", "s2")}
print("\nTaux d'abandon selon la situation de l'étudiant :")
for col in ("frais_a_jour", "boursier", "debiteur", "sexe"):
    t = taux_abandon(df[col])
    t.index = [collecte.LABELS[col][i] for i in t.index]
    print(f"\n{col} :\n{t}")
print(f"\nâge :\n{taux_abandon(TRANCHE_AGE)}")
for s in ("s1", "s2"):
    print(f"\nunités validées ({s}) :\n{taux_abandon(TRANCHE_VALID[s])}")
fil = taux_abandon(df.filiere)
fil.index = [collecte.FILIERE[i] for i in fil.index]
print(f"\nfilière :\n{fil.sort_values('abandon_%', ascending=False)}")


# ------------------------------------------------------------------ 3 et 4. Assiduité, engagement
def relation(suffixe, bornes, etiquettes):
    """Pour chaque semestre : abandon, taux de réussite et moyenne selon l'indicateur, par tranche."""
    tables = {}
    for s, nom in (("s1", "1er semestre"), ("s2", "2e semestre")):
        col = f"{s}_{suffixe}"
        tranche = pd.cut(df[col], bornes, labels=etiquettes)
        t = df.groupby(tranche, observed=True).agg(
            effectif=("abandon", "size"), abandon_pct=("abandon", lambda x: x.mean() * 100),
            taux_reussite=(f"{s}_taux_reussite", "mean"), moyenne=(f"{s}_moyenne", "mean")).round(2)
        print(f"\n{nom} :")
        print(t)
        c = df[[col, f"{s}_taux_reussite", f"{s}_moyenne", "abandon"]].corr().iloc[0]
        print(f"Corrélation avec : taux de réussite {c.iloc[1]:.2f} | moyenne {c.iloc[2]:.2f} "
              f"| abandon {c.iloc[3]:.2f}")
        tables[s] = t
    return tables


titre("3. ASSIDUITÉ ET RÉUSSITE (indicateur de remplacement : unités suivies sans évaluation)")
print("Les absences et retards n'existent pas dans le dataset. On utilise la part des unités\n"
      "suivies sans aucune évaluation passée, qui traduit un étudiant présent sur le papier\n"
      "mais absent des évaluations. Étudiants sans unité inscrite exclus (taux non calculable).")
T_ASSID = relation("taux_sans_eval", [-0.01, 0, 0.2, 1], ["aucune", "moins de 20 %", "plus de 20 %"])

titre("4. ENGAGEMENT PÉDAGOGIQUE (indicateur de remplacement : évaluations passées par unité)")
print("Les devoirs rendus et la participation n'existent pas dans le dataset. On utilise le nombre\n"
      "d'évaluations passées par unité suivie. Un chiffre très bas : l'étudiant ne se présente\n"
      "presque pas aux évaluations. Un chiffre élevé : plusieurs passages par unité (rattrapages).\n"
      "La relation n'est donc pas une droite : lire les tranches, pas la corrélation.")
T_ENGAGE = relation("eval_par_unite", [-0.01, 0.5, 1, 1.5, 2, 10],
                    ["0,5 et -", "0,5 à 1", "1 à 1,5", "1,5 à 2", "plus de 2"])
print("\nAttention : ces indicateurs sont liés mécaniquement à la réussite (une unité non évaluée\n"
      "ne peut pas être validée). Ils montrent une association, pas une cause.")

titre("5. RÉSULTATS ACADÉMIQUES ET PLATEFORMES NUMÉRIQUES")
print("Non réalisable : le dataset ne contient aucune donnée de connexion ou d'usage des plateformes.\n"
      "Aucun indicateur de remplacement honnête n'existe. À signaler comme limite dans le rapport.")


# ------------------------------------------------------------------ 6. Variables pertinentes
def cramers_v(x, y):
    """V de Cramér corrigé du biais : force du lien entre deux variables catégorielles (0 à 1)."""
    t = pd.crosstab(x, y)
    n = t.values.sum()
    r, k = t.shape
    phi2 = max(0.0, chi2_contingency(t)[0] / n - (r - 1) * (k - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-9, min(rc - 1, kc - 1))))


NOMS_VAR = {  # noms lisibles pour le tableau et le graphique
    "s1_taux_reussite": "Taux de réussite, 1er semestre", "s2_taux_reussite": "Taux de réussite, 2e semestre",
    "s1_moyenne": "Moyenne, 1er semestre", "s2_moyenne": "Moyenne, 2e semestre",
    "s1_validees": "Unités validées, 1er semestre", "s2_validees": "Unités validées, 2e semestre",
    "s1_creditees": "Unités créditées, 1er semestre", "s2_creditees": "Unités créditées, 2e semestre",
    "s1_sans_eval": "Unités sans évaluation, 1er semestre",
    "s1_eval_par_unite": "Évaluations par unité, 1er semestre",
    "s2_eval_par_unite": "Évaluations par unité, 2e semestre",
    "frais_a_jour": "Frais de scolarité à jour", "mode_candidature": "Mode de candidature",
    "age_inscription": "Âge à l'inscription", "filiere": "Filière", "boursier": "Boursier",
    "debiteur": "Débiteur", "diplome_precedent": "Diplôme précédent", "sexe": "Sexe",
    "profession_mere": "Profession de la mère",
}

titre("6. VARIABLES LES PLUS PERTINENTES (lien avec l'abandon, de 0 = aucun à 1 = total)")
CATEG = ["etat_civil", "sexe", "deplace", "diplome_precedent", "mode_candidature",
         "ordre_candidature", "filiere", "regime_cours", "qualif_mere", "qualif_pere",
         "profession_mere", "profession_pere", "debiteur", "frais_a_jour", "boursier"]
NUM = [c for c in df.select_dtypes("number").columns if c not in CATEG + ["abandon"]]
pert = pd.DataFrame(
    [(c, "catégorie", cramers_v(df[c], df.abandon)) for c in CATEG]
    + [(c, "nombre", abs(df[c].corr(df.abandon))) for c in NUM],
    columns=["variable", "type", "lien"]).sort_values("lien", ascending=False).round(2)
pert["signification"] = pert.variable.map(lambda c: NOMS_VAR.get(c, c))
print("Les 15 plus liées à l'abandon :")
print(pert.head(15).to_string(index=False))
print("\nLes 5 moins liées :")
print(pert.tail(5).to_string(index=False))


# ------------------------------------------------------------------ 7. Graphiques (4)
def barres(ax, t, titre_ax):
    ax.bar(t.index.astype(str), t["abandon_%"], color=BLEU, width=0.6)
    for i, (v, n) in enumerate(zip(t["abandon_%"], t["effectif"])):
        ax.text(i, v + 1.5, f"{v:.0f} %\n(n={n})", ha="center", fontsize=8)
    ax.axhline(df.abandon.mean() * 100, color=ROUGE, ls="--", lw=1)
    ax.set_title(titre_ax, fontsize=10)
    ax.set_ylim(0, 110)


titre("7. GRAPHIQUES (enregistrés dans figures/)")

# 1. Taux d'abandon selon la situation financière, le sexe et l'âge
fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
for ax, (col, nom) in zip(axes, [("frais_a_jour", "Frais à jour"), ("boursier", "Boursier"),
                                  ("debiteur", "Débiteur"), ("sexe", "Sexe")]):
    t = taux_abandon(df[col])
    t.index = [collecte.LABELS[col][i] for i in t.index]
    barres(ax, t, nom)
barres(axes[4], taux_abandon(TRANCHE_AGE), "Âge à l'inscription")
axes[0].set_ylabel("Taux d'abandon (%)")
fig.suptitle("Taux d'abandon selon la situation de l'étudiant (trait rouge : moyenne générale)",
             fontweight="bold")
sauver("01_abandon_selon_situation")

# 2. Abandon selon les unités validées
fig, ax = plt.subplots(figsize=(7, 4))
for s, nom, style in (("s1", "1er semestre", "-"), ("s2", "2e semestre", "--")):
    t = taux_abandon(TRANCHE_VALID[s])
    ax.plot(t.index.astype(str), t["abandon_%"], marker="o", ls=style, color=BLEU, label=nom)
ax.set_xlabel("Unités validées dans le semestre")
ax.set_ylabel("Taux d'abandon (%)")
ax.set_ylim(0, 100)
ax.legend()
ax.set_title("Moins d'unités validées, plus d'abandon", fontweight="bold")
sauver("02_abandon_selon_unites_validees")

# 3. Assiduité et engagement (indicateurs de remplacement)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, tables, nom in ((axes[0], T_ASSID, "Part des unités suivies sans évaluation (assiduité)"),
                        (axes[1], T_ENGAGE, "Évaluations passées par unité (engagement)")):
    for s, label, style in (("s1", "1er semestre", "-"), ("s2", "2e semestre", "--")):
        ax.plot(tables[s].index.astype(str), tables[s]["abandon_pct"], marker="o", ls=style,
                color=BLEU, label=label)
    ax.set_title(nom, fontsize=10)
    ax.set_ylim(0, 100)
    ax.legend()
axes[0].set_ylabel("Taux d'abandon (%)")
sauver("03_assiduite_engagement")

# 4. Variables les plus liées à l'abandon
fig, ax = plt.subplots(figsize=(8, 6))
top = pert.head(15).iloc[::-1]
ax.barh(top.signification, top.lien, color=BLEU)
ax.set_xlabel("Lien avec l'abandon (0 = aucun, 1 = total)")
ax.set_title("Les 15 variables les plus liées à l'abandon", fontweight="bold")
sauver("04_variables_les_plus_liees")


sys.stdout.close()
sys.stdout = sys.__stdout__
print(f"Terminé : résultats dans {OUT}/")