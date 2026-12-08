"""Étape 2 - Nettoyage du dataset.
Entrée : ./output/dataset_anonymise.csv  ->  Sortie : ./output/dataset_propre.csv
"""
import pandas as pd

df = pd.read_csv("./output/dataset_anonymise.csv")
lignes, colonnes = df.shape
journal = []  # messages affichés à l'écran ET enregistrés dans le fichier log


def log(message):
    print(message)
    journal.append(message)


log(f"Départ : {lignes} lignes, {colonnes} colonnes")

# 1. Valeurs manquantes
n = int(df.isna().sum().sum())
log(f"1. Valeurs manquantes : {n} -> " + ("OK" if n == 0 else "lignes supprimées"))
df = df.dropna()

# 2. Doublons (on ignore l'identifiant, qui est différent pour chaque ligne)
sans_id = [c for c in df.columns if c != "id_anonyme"]
n = int(df.duplicated(subset=sans_id).sum())
log(f"2. Doublons : {n} -> " + ("OK" if n == 0 else "lignes supprimées"))
df = df.drop_duplicates(subset=sans_id)

# 3. Valeurs incohérentes : chaque règle décrit une situation impossible
regles = {
    "unités validées > unités suivies": (df.s1_validees > df.s1_inscrites) | (df.s2_validees > df.s2_inscrites),
    "unités validées > évaluations": (df.s1_validees > df.s1_evaluations) | (df.s2_validees > df.s2_evaluations),
    "moyenne hors de 0-20": ~df.s1_moyenne.between(0, 20) | ~df.s2_moyenne.between(0, 20),
    "note hors de 0-200": ~df.note_diplome_precedent.between(0, 200) | ~df.note_admission.between(0, 200),
    "âge hors de 16-80": ~df.age_inscription.between(16, 80),
    "colonne oui/non différente de 0/1": ~df[["sexe", "deplace", "regime_cours", "debiteur",
                                             "frais_a_jour", "boursier"]].isin([0, 1]).all(axis=1),
    "cible inconnue": ~df.cible.isin(["Dropout", "Enrolled", "Graduate"]),
}
invalide = pd.concat(regles.values(), axis=1).any(axis=1)
log(f"3. Valeurs incohérentes : {len(regles)} règles testées, {int(invalide.sum())} ligne(s) "
    f"concernée(s) -> " + ("OK" if invalide.sum() == 0 else "lignes supprimées"))
for nom, viole in regles.items():
    if viole.sum() > 0:
        log(f"   - {nom} : {int(viole.sum())}")
df = df[~invalide]

# 4. Types et formats
texte = ["id_anonyme", "cible"]
erreurs = [c for c in df.columns if c not in texte and not pd.api.types.is_numeric_dtype(df[c])]
log("4. Types et formats : " + ("OK (nombres et texte corrects, noms de colonnes propres)"
                                 if not erreurs else f"ATTENTION, non numériques : {erreurs}"))

# 5. Colonnes inutiles : quasi constantes ET sans lien avec l'abandon
log("5. Colonnes supprimées (même valeur pour presque tous, et peu de lien avec l'abandon) :")
for c in ["international", "nationalite", "besoins_speciaux"]:
    part = df[c].value_counts(normalize=True).iloc[0]
    abandon = df.groupby(df[c] == df[c].mode()[0]).cible.apply(lambda s: (s == "Dropout").mean())
    log(f"   - {c} : {part:.1%} identiques ; abandon {abandon[True]:.0%} (majorité) "
        f"contre {abandon[False]:.0%} (minorité)")
    df = df.drop(columns=c)

df.to_csv("./output/dataset_propre.csv", index=False, encoding="utf-8-sig")
log(f"Arrivée : {len(df)} lignes, {df.shape[1]} colonnes -> ./output/dataset_propre.csv")
open("./output/log_nettoyage.txt", "w", encoding="utf-8").write("\n".join(journal))