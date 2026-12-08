"""Module de collecte et de stockage - Validation 1.
Source : UCI "Predict Students' Dropout and Academic Success" (CC BY 4.0).
Étapes : chargement -> nettoyage -> renommage -> anonymisation -> fichiers CSV -> échantillon.
"""
import os

import pandas as pd

SOURCE_CSV = "./input/data.csv"
OUTPUT_DIR = "./output"  # dossier où sont enregistrés les fichiers générés

OUI_NON = "1 = oui, 0 = non"
S = "semestre"
# (nom original, nom retenu, catégorie, type, description, valeurs)
SPEC = [
    ("Marital status", "etat_civil", "Profil", "catégoriel", "Situation familiale",
     "1 célibataire, 2 marié(e), 3 veuf(ve), 4 divorcé(e), 5 union de fait, 6 séparé(e)"),
    ("Gender", "sexe", "Profil", "binaire", "Sexe", "1 homme, 0 femme"),
    ("Age at enrollment", "age_inscription", "Profil", "entier", "Âge à l'inscription", "années"),
    ("Nacionality", "nationalite", "Profil", "catégoriel", "Nationalité", "code UCI (voir table_decodage)"),
    ("International", "international", "Profil", "binaire", "Étudiant international", OUI_NON),
    ("Displaced", "deplace", "Profil", "binaire", "Déplacé de son lieu de résidence", OUI_NON),
    ("Educational special needs", "besoins_speciaux", "Profil", "binaire",
     "Besoins éducatifs spéciaux", OUI_NON),
    ("Previous qualification", "diplome_precedent", "Parcours antérieur", "catégoriel",
     "Niveau du diplôme précédent", "code UCI (voir table_decodage)"),
    ("Previous qualification (grade)", "note_diplome_precedent", "Parcours antérieur", "réel",
     "Note du diplôme précédent", "0 à 200"),
    ("Admission grade", "note_admission", "Parcours antérieur", "réel",
     "Note d'admission", "0 à 200"),
    ("Application mode", "mode_candidature", "Inscription", "catégoriel",
     "Mode de candidature", "code UCI (voir table_decodage)"),
    ("Application order", "ordre_candidature", "Inscription", "entier",
     "Rang du vœu", "0 = premier choix ... 9 = dernier"),
    ("Course", "filiere", "Inscription", "catégoriel", "Filière suivie", "code UCI, 17 filières (voir table_decodage)"),
    ("Daytime/evening attendance", "regime_cours", "Inscription", "binaire",
     "Cours de jour ou du soir", "1 jour, 0 soir"),
    ("Mother's qualification", "qualif_mere", "Contexte social", "catégoriel",
     "Niveau d'études de la mère", "code UCI (voir table_decodage)"),
    ("Father's qualification", "qualif_pere", "Contexte social", "catégoriel",
     "Niveau d'études du père", "code UCI (voir table_decodage)"),
    ("Mother's occupation", "profession_mere", "Contexte social", "catégoriel",
     "Profession de la mère", "code UCI (voir table_decodage)"),
    ("Father's occupation", "profession_pere", "Contexte social", "catégoriel",
     "Profession du père", "code UCI (voir table_decodage)"),
    ("Debtor", "debiteur", "Situation financière", "binaire",
     "Dettes envers l'établissement", OUI_NON),
    ("Tuition fees up to date", "frais_a_jour", "Situation financière", "binaire",
     "Frais de scolarité à jour", OUI_NON),
    ("Scholarship holder", "boursier", "Situation financière", "binaire", "Boursier", OUI_NON),
]
# Variables académiques : identiques pour les deux semestres
for n, p in (("1st", "s1"), ("2nd", "s2")):
    SPEC += [
        (f"Curricular units {n} sem (credited)", f"{p}_creditees", "Académique", "entier",
         f"Unités créditées (reconnues) au {n} {S}", "nombre"),
        (f"Curricular units {n} sem (enrolled)", f"{p}_inscrites", "Académique", "entier",
         f"Unités inscrites au {n} {S}", "nombre"),
        (f"Curricular units {n} sem (evaluations)", f"{p}_evaluations", "Académique", "entier",
         f"Évaluations passées au {n} {S}", "nombre"),
        (f"Curricular units {n} sem (approved)", f"{p}_validees", "Académique", "entier",
         f"Unités validées au {n} {S}", "nombre"),
        (f"Curricular units {n} sem (grade)", f"{p}_moyenne", "Académique", "réel",
         f"Moyenne du {n} {S}", "0 à 20"),
        (f"Curricular units {n} sem (without evaluations)", f"{p}_sans_eval", "Académique",
         "entier", f"Unités sans évaluation au {n} {S}", "nombre"),
    ]
SPEC.append(("Target", "cible", "Cible", "catégoriel", "Devenir de l'étudiant",
             "Dropout (abandon), Enrolled (inscrit), Graduate (diplômé)"))

# Variables écartées (indicateurs macroéconomiques, pas liés à l'étudiant)
ECARTEES = ["Unemployment rate", "Inflation rate", "GDP"]

# Tables de décodage : variable -> {code: libellé}
LABELS = {
    "etat_civil": {1: "Célibataire", 2: "Marié(e)", 3: "Veuf(ve)", 4: "Divorcé(e)",
                   5: "Union de fait", 6: "Séparé(e)"},
    "sexe": {1: "Homme", 0: "Femme"},
    "regime_cours": {1: "Jour", 0: "Soir"},
}
for c in ("international", "deplace", "besoins_speciaux", "debiteur", "frais_a_jour", "boursier"):
    LABELS[c] = {1: "Oui", 0: "Non"}
# La cible est déjà textuelle ; on documente ses trois modalités
LABELS_CIBLE = {"Dropout": "Abandon", "Enrolled": "Toujours inscrit", "Graduate": "Diplômé"}

# --- Codes UCI (source : description des variables du dataset UCI, traduite en français) ---
MODE_CANDIDATURE = {
    1: "1ère phase - contingent général", 2: "Ordonnance n° 612/93",
    5: "1ère phase - contingent spécial (Açores)",
    7: "Titulaires d'autres diplômes de l'enseignement supérieur",
    10: "Ordonnance n° 854-B/99", 15: "Étudiant international (licence)",
    16: "1ère phase - contingent spécial (Madère)", 17: "2ème phase - contingent général",
    18: "3ème phase - contingent général",
    26: "Ordonnance n° 533-A/99, point b2 (plan différent)",
    27: "Ordonnance n° 533-A/99, point b3 (autre établissement)", 39: "Plus de 23 ans",
    42: "Transfert", 43: "Changement de filière",
    44: "Titulaires d'un diplôme de spécialisation technologique",
    51: "Changement d'établissement/de filière",
    53: "Titulaires d'un diplôme de cycle court",
    57: "Changement d'établissement/de filière (international)",
}
FILIERE = {
    33: "Technologies de production de biocarburants", 171: "Animation et conception multimédia",
    8014: "Service social (cours du soir)", 9003: "Agronomie", 9070: "Conception de communication",
    9085: "Soins infirmiers vétérinaires", 9119: "Ingénierie informatique", 9130: "Équiculture",
    9147: "Gestion", 9238: "Service social", 9254: "Tourisme", 9500: "Soins infirmiers",
    9556: "Hygiène bucco-dentaire", 9670: "Gestion de la publicité et du marketing",
    9773: "Journalisme et communication", 9853: "Éducation de base",
    9991: "Gestion (cours du soir)",
}
DIPLOME_PRECEDENT = {
    1: "Enseignement secondaire", 2: "Supérieur - licence", 3: "Supérieur - diplôme",
    4: "Supérieur - master", 5: "Supérieur - doctorat", 6: "Fréquentation de l'enseignement supérieur",
    9: "12e année - non terminée", 10: "11e année - non terminée", 12: "Autre - 11e année",
    14: "10e année", 15: "10e année - non terminée",
    19: "Enseignement de base 3e cycle (9e/10e/11e année) ou équivalent",
    38: "Enseignement de base 2e cycle (6e/7e/8e année) ou équivalent",
    39: "Formation technique spécialisée", 40: "Supérieur - licence (1er cycle)",
    42: "Formation technique supérieure professionnelle", 43: "Supérieur - master (2e cycle)",
}
NATIONALITE = {
    1: "Portugais", 2: "Allemand", 6: "Espagnol", 11: "Italien", 13: "Néerlandais",
    14: "Anglais", 17: "Lituanien", 21: "Angolais", 22: "Capverdien", 24: "Guinéen",
    25: "Mozambicain", 26: "Santoméen", 32: "Turc", 41: "Brésilien", 62: "Roumain",
    100: "Moldave", 101: "Mexicain", 103: "Ukrainien", 105: "Russe", 108: "Cubain",
    109: "Colombien",
}
# Niveaux d'études des parents (mère et père partagent le même codage)
QUALIF_PARENTS = {
    1: "Secondaire - 12e année ou équivalent", 2: "Supérieur - licence", 3: "Supérieur - diplôme",
    4: "Supérieur - master", 5: "Supérieur - doctorat", 6: "Fréquentation de l'enseignement supérieur",
    9: "12e année - non terminée", 10: "11e année - non terminée", 11: "7e année (ancienne)",
    12: "Autre - 11e année", 13: "2e année du cours complémentaire du lycée", 14: "10e année",
    18: "Cours de commerce général",
    19: "Enseignement de base 3e cycle (9e/10e/11e année) ou équivalent",
    20: "Cours complémentaire du secondaire", 22: "Cours technico-professionnel",
    25: "Cours complémentaire du secondaire - non terminé", 26: "7e année",
    27: "2e cycle du secondaire général", 29: "9e année - non validée", 30: "8e année",
    31: "Cours général d'administration et de commerce",
    33: "Comptabilité et administration complémentaires", 34: "Inconnu", 35: "Analphabète",
    36: "Sait lire sans avoir suivi 4 ans de scolarité",
    37: "Enseignement de base 1er cycle (4e/5e année) ou équivalent",
    38: "Enseignement de base 2e cycle (6e/7e/8e année) ou équivalent",
    39: "Cours de spécialisation technologique", 40: "Supérieur - licence (1er cycle)",
    41: "Études supérieures spécialisées", 42: "Cours technique supérieur professionnel",
    43: "Supérieur - master (2e cycle)", 44: "Supérieur - doctorat (3e cycle)",
}
# Professions des parents (mère et père partagent le même codage)
PROFESSIONS = {
    0: "Étudiant", 1: "Dirigeants, directeurs et cadres supérieurs",
    2: "Spécialistes des activités intellectuelles et scientifiques",
    3: "Techniciens et professions intermédiaires", 4: "Personnel administratif",
    5: "Services à la personne, sécurité et vendeurs",
    6: "Agriculteurs et ouvriers qualifiés (agriculture, pêche, sylviculture)",
    7: "Ouvriers qualifiés de l'industrie, de la construction et artisans",
    8: "Opérateurs de machines et ouvriers de montage", 9: "Ouvriers non qualifiés",
    10: "Forces armées", 90: "Autre situation", 99: "(vide)",
    101: "Officiers des forces armées", 102: "Sergents des forces armées",
    103: "Autres personnels des forces armées",
    112: "Directeurs de services administratifs et commerciaux",
    114: "Directeurs d'hôtels, restaurants, commerces et autres services",
    121: "Spécialistes des sciences physiques, mathématiques, ingénierie",
    122: "Professionnels de la santé", 123: "Enseignants",
    124: "Spécialistes de la finance, comptabilité, administration, relations publiques",
    125: "Spécialistes des TIC", 131: "Techniciens scientifiques et d'ingénierie (niveau intermédiaire)",
    132: "Techniciens de la santé (niveau intermédiaire)",
    134: "Techniciens des services juridiques, sociaux, sportifs, culturels (niveau intermédiaire)",
    135: "Techniciens des TIC", 141: "Employés de bureau, secrétaires, saisie de données",
    143: "Opérateurs de comptabilité, statistiques, services financiers",
    144: "Autres personnels de soutien administratif", 151: "Personnel de services à la personne",
    152: "Vendeurs", 153: "Personnel de soins personnels", 154: "Services de protection et sécurité",
    161: "Agriculteurs et ouvriers agricoles qualifiés", 163: "Agriculture de subsistance, pêche, chasse",
    171: "Ouvriers qualifiés du bâtiment (hors électriciens)",
    172: "Ouvriers qualifiés de la métallurgie et du travail des métaux",
    173: "Ouvriers qualifiés de l'imprimerie, instruments de précision, bijouterie, artisans",
    174: "Ouvriers qualifiés de l'électricité et de l'électronique",
    175: "Ouvriers de l'agroalimentaire, du bois, de l'habillement et autres métiers",
    181: "Opérateurs d'installations fixes et de machines", 182: "Ouvriers de montage",
    183: "Conducteurs de véhicules et d'engins mobiles", 191: "Personnel de nettoyage",
    192: "Ouvriers non qualifiés de l'agriculture, élevage, pêche, sylviculture",
    193: "Ouvriers non qualifiés (industries extractives, construction, fabrication, transports)",
    194: "Aides à la préparation des repas", 195: "Vendeurs ambulants et prestataires de rue",
}
LABELS_UCI = {
    "mode_candidature": MODE_CANDIDATURE, "filiere": FILIERE,
    "diplome_precedent": DIPLOME_PRECEDENT, "nationalite": NATIONALITE,
    "qualif_mere": QUALIF_PARENTS, "qualif_pere": QUALIF_PARENTS,
    "profession_mere": PROFESSIONS, "profession_pere": PROFESSIONS,
}


def anonymize(i: int) -> str:
    """Identifiant séquentiel ETU0001, ETU0002... (aucune donnée nominative dans la source)."""
    return f"ETU{i + 1:04d}"


def load_clean(path=SOURCE_CSV) -> pd.DataFrame:
    """Charge le CSV, nettoie les noms, écarte les colonnes inutiles, renomme, anonymise."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()  # retire la tabulation parasite
    df = df.drop(columns=ECARTEES)
    df = df.rename(columns={o: n for o, n, *_ in SPEC})
    df.insert(0, "id_anonyme", [anonymize(i) for i in range(len(df))])
    return df[["id_anonyme"] + [n for _, n, *_ in SPEC]]


def table_decodage() -> pd.DataFrame:
    """Table de décodage : une ligne par (variable, code)."""
    rows = [(v, code, lib) for v, m in {**LABELS, **LABELS_UCI}.items() for code, lib in m.items()]
    rows += [("cible", code, lib) for code, lib in LABELS_CIBLE.items()]
    return pd.DataFrame(rows, columns=["variable", "code", "libelle"])


def dictionnaire() -> pd.DataFrame:
    rows = [("id_anonyme", "-", "Identifiant", "texte",
             "Identifiant anonymisé séquentiel", "ETU0001 à ETU4424")]
    rows += [(n, o, c, t, d, v) for o, n, c, t, d, v in SPEC]
    return pd.DataFrame(rows, columns=["variable", "nom_original", "categorie", "type",
                                       "description", "valeurs"])


def echantillon(df: pd.DataFrame, n_par_classe=7, seed=1) -> pd.DataFrame:
    """Échantillon équilibré sur la cible, avec codes simples décodés."""
    s = df.groupby("cible", group_keys=False).sample(n_par_classe, random_state=seed)
    s = s.replace({c: m for c, m in {**LABELS, **LABELS_UCI}.items()})
    return s.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)  # sans effet si le dossier existe déjà
    df = load_clean()
    df.to_csv(f"{OUTPUT_DIR}/dataset_anonymise.csv", index=False, encoding="utf-8-sig")
    dictionnaire().to_csv(f"{OUTPUT_DIR}/dictionnaire_donnees.csv", index=False,
                          encoding="utf-8-sig")
    table_decodage().to_csv(f"{OUTPUT_DIR}/table_decodage.csv", index=False,
                            encoding="utf-8-sig")
    ech = echantillon(df)
    ech.to_csv(f"{OUTPUT_DIR}/echantillon_anonymise.csv", index=False, encoding="utf-8-sig")
    print(df.shape, "| valeurs manquantes :", int(df.isna().sum().sum()))
    print(df.cible.value_counts().to_string())
    print(ech.iloc[:5, :12].to_string())