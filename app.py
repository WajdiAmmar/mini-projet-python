"""Étape 4 - Application : estimer le risque d'abandon d'un étudiant.

Deux onglets :
  - Saisir un étudiant : formulaire -> risque, alerte et facteurs principaux
  - Importer un fichier : plusieurs étudiants (CSV) -> liste triée par risque ; clic sur une ligne
    pour voir ses facteurs

Il faut avoir lancé entrainer_modele.py avant (il crée le modèle enregistré).
Lancer depuis le dossier du projet :  python app.py

Les résultats sont une aide à la décision, jamais une décision automatique.
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

import collecte  # libellés des codes (filières, professions...)
import risque

FACTEURS_AFFICHES = 5
COULEURS = {"Faible": "#2E8B57", "Moyen": "#E08E0B", "Élevé": "#C0392B"}
ALERTES = {"Élevé": "ALERTE : situation à examiner en priorité.",
           "Moyen": "À surveiller : zone d'incertitude.",
           "Faible": "Pas d'alerte (un risque faible n'est pas un risque nul)."}
OUI_NON = collecte.LABELS["frais_a_jour"]  # {1: "Oui", 0: "Non"}
LABELS = collecte.LABELS_UCI

# (colonne, texte affiché, liste de choix {code: texte}  OU  (minimum, maximum) pour un nombre)
CHAMPS = [
    ("sexe", "Sexe", collecte.LABELS["sexe"]),
    ("age_inscription", "Âge à l'inscription", (15, 90)),
    ("etat_civil", "État civil", collecte.LABELS["etat_civil"]),
    ("deplace", "Étudiant déplacé", OUI_NON),
    ("diplome_precedent", "Diplôme précédent", LABELS["diplome_precedent"]),
    ("note_diplome_precedent", "Note du diplôme précédent (0-200)", (0, 200)),
    ("note_admission", "Note d'admission (0-200)", (0, 200)),
    ("mode_candidature", "Mode de candidature", LABELS["mode_candidature"]),
    ("ordre_candidature", "Rang du vœu (0 = premier choix)", (0, 9)),
    ("filiere", "Filière", LABELS["filiere"]),
    ("regime_cours", "Cours de jour ou du soir", collecte.LABELS["regime_cours"]),
    ("qualif_mere", "Études de la mère", LABELS["qualif_mere"]),
    ("qualif_pere", "Études du père", LABELS["qualif_pere"]),
    ("profession_mere", "Profession de la mère", LABELS["profession_mere"]),
    ("profession_pere", "Profession du père", LABELS["profession_pere"]),
    ("debiteur", "Dettes envers l'établissement", OUI_NON),
    ("frais_a_jour", "Frais de scolarité à jour", OUI_NON),
    ("boursier", "Boursier", OUI_NON),
    ("s1_inscrites", "Unités suivies au 1er semestre", (0, 40)),
    ("s1_validees", "Unités validées au 1er semestre", (0, 40)),
    ("s1_evaluations", "Évaluations passées au 1er semestre", (0, 60)),
    ("s1_moyenne", "Moyenne du 1er semestre (0-20)", (0, 20)),
    ("s1_creditees", "Unités créditées au 1er semestre", (0, 40)),
    ("s1_sans_eval", "Unités sans évaluation au 1er semestre", (0, 40)),
]
REQUIS = [colonne for colonne, _, _ in CHAMPS]  # colonnes nécessaires, aussi pour un fichier importé
# Vérification : le formulaire doit fournir exactement ce que le modèle attend
assert set(REQUIS) | {"s1_taux_reussite"} == set(risque.COLONNES)

fenetre = tk.Tk()
fenetre.title("Estimation du risque de décrochage")
fenetre.geometry("1100x760")

try:
    modele = risque.charger()
except FileNotFoundError:
    messagebox.showerror("Modèle introuvable",
                         "Lancez d'abord entrainer_modele.py depuis le dossier du projet.")
    raise SystemExit


# ------------------------------------------------------------------ Affichage du résultat
def creer_resultat(parent):
    """Zone d'affichage : niveau de risque, probabilité, alerte et facteurs principaux."""
    cadre = ttk.LabelFrame(parent, text="Résultat", padding=10)
    res = {"niveau": ttk.Label(cadre, text="-", font=("Segoe UI", 18, "bold")),
           "proba": ttk.Label(cadre, text="Aucune estimation pour le moment."),
           "alerte": ttk.Label(cadre, text="", font=("Segoe UI", 10, "bold")),
           "facteurs": ttk.Label(cadre, text="", justify="left")}
    for widget in res.values():
        widget.pack(anchor="w", pady=2)
    return cadre, res


def afficher(res, etudiant):
    """Calcule et affiche le risque de l'étudiant (tableau d'une seule ligne)."""
    proba, niveau = risque.predire(modele, etudiant)
    niveau = str(niveau[0])
    facteurs = risque.expliquer(modele, etudiant).head(FACTEURS_AFFICHES)
    lignes = [("↑ augmente le risque" if v > 0 else "↓ diminue le risque") + " : " + nom
              for nom, v in facteurs.items()]
    res["niveau"].config(text=f"Risque {niveau.lower()}", foreground=COULEURS[niveau])
    res["proba"].config(text=f"Probabilité d'abandon estimée : {proba[0]:.0%}")
    res["alerte"].config(text=ALERTES[niveau], foreground=COULEURS[niveau])
    res["facteurs"].config(text="Facteurs principaux :\n" + "\n".join(lignes))


def avertissement(parent):
    ttk.Label(parent, foreground="#555555", wraplength=1000, text=(
        "Estimation statistique d'aide à la décision : elle ne constitue pas une décision "
        "automatique concernant l'étudiant.")).pack(anchor="w", padx=10, pady=(0, 6))


onglets = ttk.Notebook(fenetre)
onglets.pack(fill="both", expand=True, padx=8, pady=8)

# ------------------------------------------------------------------ Onglet 1 : saisie
onglet1 = ttk.Frame(onglets)
onglets.add(onglet1, text="  Saisir un étudiant  ")
formulaire = ttk.Frame(onglet1)
formulaire.pack(padx=10, pady=10)
saisies = {}  # colonne -> (case de saisie, choix ou bornes)

for i, (colonne, texte, option) in enumerate(CHAMPS):
    ligne, bloc = i % 12, i // 12  # 12 champs par colonne, 2 colonnes
    ttk.Label(formulaire, text=texte).grid(row=ligne, column=2 * bloc, sticky="e", padx=(14, 4), pady=3)
    if isinstance(option, dict):
        case = ttk.Combobox(formulaire, values=[option[k] for k in sorted(option)],
                            state="readonly", width=38)
    else:
        case = ttk.Entry(formulaire, width=12)
    case.grid(row=ligne, column=2 * bloc + 1, sticky="w", pady=3)
    saisies[colonne] = (case, option)


def lire_saisie():
    """Lit le formulaire et renvoie un tableau d'une ligne (ou une erreur claire)."""
    valeurs = {}
    for colonne, texte, option in CHAMPS:
        case, _ = saisies[colonne]
        contenu = case.get().strip()
        if not contenu:
            raise ValueError(f"Champ à remplir : {texte}")
        if isinstance(option, dict):  # on retrouve le code à partir du texte choisi
            valeurs[colonne] = next(code for code, nom in option.items() if nom == contenu)
        else:
            try:
                nombre = float(contenu.replace(",", "."))
            except ValueError:
                raise ValueError(f"Nombre attendu : {texte}")
            if not option[0] <= nombre <= option[1]:
                raise ValueError(f"{texte} : la valeur doit être entre {option[0]} et {option[1]}")
            valeurs[colonne] = nombre
    if valeurs["s1_validees"] > valeurs["s1_inscrites"]:
        raise ValueError("Les unités validées ne peuvent pas dépasser les unités suivies.")
    return pd.DataFrame([valeurs])


def estimer_saisie():
    try:
        etudiant = lire_saisie()
    except ValueError as erreur:
        messagebox.showwarning("Données à corriger", str(erreur))
        return
    afficher(resultat1, etudiant)


def effacer():
    for case, option in saisies.values():
        case.set("") if isinstance(option, dict) else case.delete(0, "end")


boutons = ttk.Frame(onglet1)
boutons.pack()
ttk.Button(boutons, text="Estimer le risque", command=estimer_saisie).pack(side="left", padx=6)
ttk.Button(boutons, text="Effacer", command=effacer).pack(side="left", padx=6)
cadre1, resultat1 = creer_resultat(onglet1)
cadre1.pack(fill="x", padx=10, pady=10)
avertissement(onglet1)

# ------------------------------------------------------------------ Onglet 2 : import
onglet2 = ttk.Frame(onglets)
onglets.add(onglet2, text="  Importer un fichier  ")
importes = {}  # garde le tableau importé pour afficher les facteurs d'une ligne choisie

ttk.Label(onglet2, wraplength=1000, text=(
    "Importez un fichier CSV avec une ligne par étudiant. Il doit contenir les mêmes colonnes que "
    "dataset_propre.csv (la colonne cible n'est pas nécessaire).")).pack(anchor="w", padx=10, pady=(10, 4))
etat = ttk.Label(onglet2, text="")


def importer():
    chemin = filedialog.askopenfilename(filetypes=[("Fichiers CSV", "*.csv")])
    if not chemin:
        return
    try:
        df = pd.read_csv(chemin, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as erreur:
        messagebox.showerror("Fichier illisible", str(erreur))
        return
    manquantes = [c for c in REQUIS if c not in df.columns]
    if manquantes:
        messagebox.showerror("Colonnes manquantes", ", ".join(manquantes))
        return
    if df[REQUIS].isna().any().any():
        messagebox.showerror("Valeurs manquantes", "Certaines cases des colonnes nécessaires sont vides.")
        return
    proba, niveau = risque.predire(modele, df)
    importes["df"] = df.reset_index(drop=True)
    tableau.delete(*tableau.get_children())
    for i in proba.argsort()[::-1]:  # les plus risqués en premier
        identifiant = df["id_anonyme"].iloc[i] if "id_anonyme" in df.columns else f"Ligne {i + 1}"
        tableau.insert("", "end", iid=str(i), tags=(str(niveau[i]),),
                       values=(identifiant, f"{proba[i]:.0%}", niveau[i]))
    nb = pd.Series(niveau).value_counts()
    etat.config(text=f"{len(df)} étudiants : {nb.get('Élevé', 0)} à risque élevé, "
                     f"{nb.get('Moyen', 0)} à risque moyen, {nb.get('Faible', 0)} à risque faible. "
                     "Cliquez sur une ligne pour voir les facteurs.")


def choisir_ligne(_evenement):
    if tableau.selection():
        afficher(resultat2, importes["df"].iloc[[int(tableau.selection()[0])]])


ttk.Button(onglet2, text="Importer un fichier CSV", command=importer).pack(anchor="w", padx=10, pady=4)
etat.pack(anchor="w", padx=10)
zone = ttk.Frame(onglet2)
zone.pack(fill="both", expand=True, padx=10, pady=6)
tableau = ttk.Treeview(zone, columns=("etudiant", "proba", "niveau"), show="headings", height=10)
for cle, titre in (("etudiant", "Étudiant"), ("proba", "Probabilité d'abandon"), ("niveau", "Niveau de risque")):
    tableau.heading(cle, text=titre)
for niveau_, couleur in COULEURS.items():
    tableau.tag_configure(niveau_, foreground=couleur)
defilement = ttk.Scrollbar(zone, command=tableau.yview)
tableau.configure(yscrollcommand=defilement.set)
tableau.pack(side="left", fill="both", expand=True)
defilement.pack(side="right", fill="y")
tableau.bind("<<TreeviewSelect>>", choisir_ligne)
cadre2, resultat2 = creer_resultat(onglet2)
cadre2.pack(fill="x", padx=10, pady=6)
avertissement(onglet2)

fenetre.mainloop()