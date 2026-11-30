# ==========================================
# IMPORTATION DES LIBRAIRIES
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# ==========================================
# CHARGER LES DONNEES 
# ==========================================
donnee_brut = pd.read_excel(
    "default of credit card clients.xlsx",
    header=1
)

print("Aperçu des données :", donnee_brut["PAY_0"])
print("Dimensions :", donnee_brut.shape) # Il y a 30000 clients et 25 variables (1 variable identifiant + 23 variables + 1 variable cible)
print("\nValeurs manquantes :")
print(donnee_brut.isna().sum()) # Il n'y a aucunes variables manquantes 

# ==========================================
# EXPLORATION DES DONNEES 
# ==========================================

# Variables financières
variables_bill = [f"BILL_AMT{i}" for i in range(1, 7)]
variables_paiement = [f"PAY_AMT{i}" for i in range(1, 7)]

variables_financieres = (
    ["LIMIT_BAL"] + variables_bill + variables_paiement
)


# ==========================================
# 1.CONTROLES DE COHERENCE
# ==========================================

# Identifiants dupliqués
print("Identifiants dupliqués :")
print(donnee_brut["ID"].duplicated().sum())

# Lignes entièrement identiques
print("\nLignes identiques :")
print(donnee_brut.duplicated().sum())

# Plafonds de crédit nuls ou négatifs
print("\nPlafonds nuls ou négatifs :")
print((donnee_brut["LIMIT_BAL"] <= 0).sum())

# Relevés dépassant le plafond de crédit
print("\nRelevés supérieurs au plafond :")

for variable in variables_bill:
    nombre = (
        donnee_brut[variable] > donnee_brut["LIMIT_BAL"]
    ).sum()

    print(variable, ":", nombre)

# Paiements négatifs
print("\nPaiements négatifs :")

for variable in variables_paiement:
    nombre = (donnee_brut[variable] < 0).sum()
    print(variable, ":", nombre)


# CONTROLES DE COHERENCE :
#
# Aucun identifiant dupliqué ni aucune ligne identique.
# Aucun plafond nul ou négatif et aucun paiement négatif.
#
# Certains relevés dépassent le plafond de crédit
# (2,66 % à 7,05 % des clients selon le mois).
# Ces dépassements peuvent notamment être liés
# à des frais, intérêts ou dépassements autorisés.
#
# DECISION :
# Conserver toutes les observations.
# Aucune erreur certaine n'a été identifiée.
# Les dépassements de plafond peuvent apporter
# une information utile pour prédire le défaut.


# ==========================================
# 2. EXPLORATION DES VARIABLES PERSONNELLES
# ==========================================

# Sexe et situation familiale
for variable in ["SEX", "MARRIAGE"]:

    resultat = donnee_brut.groupby(variable).agg(
        effectif=("ID", "count"),
        taux_defaut=(
            "default payment next month",
            "mean"
        )
    )

    resultat["taux_defaut"] *= 100

    print("\n", variable)
    print(resultat.round(2))


# Age : statistiques descriptives
print("\nAGE")
print(donnee_brut["AGE"].describe())

# Création de tranches d'âge pour l'exploration
donnee_explo = donnee_brut.copy()

donnee_explo["tranche_age"] = pd.cut(
    donnee_explo["AGE"],
    bins=[0, 30, 40, 50, 60, float("inf")],
    labels=["21-30", "31-40", "41-50", "51-60", "Plus de 60"]
)

# Taux de défaut par tranche d'âge
resultat_age = donnee_explo.groupby(
    "tranche_age", observed=True
).agg(
    effectif=("ID", "count"),
    taux_defaut=("default payment next month", "mean")
)

resultat_age["taux_defaut"] *= 100

print("\nDéfaut selon l'âge")
print(resultat_age.round(2))


# VARIABLES PERSONNELLES :
#
# SEX :
# Le taux de défaut est de 24,17 % chez les hommes
# contre 20,78 % chez les femmes.
#
# MARRIAGE :
# Les taux varient selon la situation familiale.
# Attention aux faibles effectifs des codes 0 et 3.
#
# AGE :
# Les 31-40 ans ont le taux le plus faible (20,43 %).
# Le taux augmente ensuite avec les tranches d'âge,
# mais les plus de 60 ans sont peu nombreux.
#
# DECISION :
# Conserver ces variables pour l'exploration et
# l'évaluation des différences entre groupes.
# Leur utilisation dans les modèles reste à décider,
# en tenant compte des risques de discrimination.

# ==========================================
# 3. EXPLORATION DES VARIABLES FINANCIERES
# ==========================================

# Statistiques descriptives
print("\nSTATISTIQUES DES VARIABLES FINANCIERES")
print(
    donnee_brut[variables_financieres]
    .describe()
    .round(2)
    .T
)

# Proportion de valeurs négatives et nulles
for variable in variables_financieres:
    print(
        variable,
        "| Négatives :",
        round((donnee_brut[variable] < 0).mean() * 100, 2),
        "%",
        "| Nulles :",
        round((donnee_brut[variable] == 0).mean() * 100, 2),
        "%"
    )

# LIMIT_BAL :
# Tous les plafonds sont strictement positifs.
# Décision : conserver toutes les valeurs.

# BILL_AMT :
# Certains relevés sont négatifs ou nuls.
# Ces valeurs peuvent correspondre à des situations
# financières réelles et ne sont pas forcément des erreurs.
# Décision : conserver les valeurs négatives et nulles.

# PAY_AMT :
# Aucun paiement négatif, mais de nombreux paiements nuls.
# Un paiement nul ne signifie pas nécessairement un défaut.
# Décision : conserver les zéros.

# VALEURS EXTREMES :
# Les distributions présentent des montants très élevés.
# Rien ne justifie de les supprimer uniquement parce
# qu'ils sont éloignés des autres observations.
# Décision : ne pas appliquer de suppression automatique
# des valeurs extrêmes.

# ==========================================
# 4. VALEURS NON DOCUMENTÉES
# ==========================================

for variable in ["EDUCATION", "MARRIAGE"]:
    print("\n", variable)
    print(donnee_brut[variable].value_counts().sort_index())


# EDUCATION :
# Les codes 0, 5 et 6 sont non documentés (345 clients, soit 1,15 %).
# Leur signification est inconnue et ils peuvent représenter
# des situations différentes.
# Décision : les conserver séparément pour éviter une perte
# d'information. Une suppression reste envisageable.


# MARRIAGE :
# Le code 0 est non documenté (54 clients, soit 0,18 %).
# Impossible de déterminer sa signification.
# Décision : le conserver comme catégorie inconnue
# pour ne pas supprimer inutilement des observations.


mois = [
    ("PAY_0", "PAY_AMT1", "BILL_AMT2"),
    ("PAY_2", "PAY_AMT2", "BILL_AMT3"),
    ("PAY_3", "PAY_AMT3", "BILL_AMT4"),
    ("PAY_4", "PAY_AMT4", "BILL_AMT5"),
    ("PAY_5", "PAY_AMT5", "BILL_AMT6")
]

for statut, paiement, facture in mois:

    # Clients avec codes non documentés et code -1
    clients = donnee_brut[
        donnee_brut[statut].isin([-2, -1, 0])
        & (donnee_brut[facture] > 0)
    ].copy()

    # Rapport paiement / relevé précédent
    clients["ratio"] = (
        clients[paiement] / clients[facture]
    ) * 100

    resultat = clients.groupby(statut).agg(
        effectif=("ratio", "count"),
        taux_median=("ratio", "median"),
        pct_paiement_total=(
            "ratio",
            lambda x: (x >= 100).mean() * 100
        )
    )

    print("\n", statut)
    print(resultat.round(2))

# PAY_x :
# Les comportements sont similaires sur les cinq mois étudiés.
# -2 : environ 93 à 96 % des clients analysés paient au moins
#      l'équivalent du relevé précédent.
#      Hypothèse : remboursement important ou intégral.
# -1 : paiement dans les délais (documenté).
#  0 : paiements généralement faibles par rapport au relevé.
#      Hypothèse : crédit renouvelable avec remboursement partiel.
#
# Ces hypothèses ne sont pas des définitions confirmées.
# Décision : conserver les codes distincts car ils semblent
# représenter des comportements financiers différents.

# ==========================================
# PREPARATION DES DONNEES POUR L'EXPLOITATION
# ==========================================

# ==========================================
# 1. SÉPARATION DES DONNÉES 
# ==========================================

# Séparation des variables explicatives et de la cible
X = donnee_brut.drop(columns=["ID", "default payment next month"])
y = donnee_brut["default payment next month"]

# 70 % entraînement et 30 % temporaire
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=1
)

# 15 % validation et 15 % test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=1
)

# Vérification des dimensions
print("Entraînement :", X_train.shape) # (21000, 23) OK 
print("Validation :", X_val.shape) # (4500, 23) OK
print("Test :", X_test.shape) # (4500, 23) OK 

# Vérification des proportions de défaut (stratify)
print("\nProportion de défaut (%) :")
print("Entraînement :", round(y_train.mean() * 100, 2)) # 22.12 
print("Validation :", round(y_val.mean() * 100, 2)) # 22.11
print("Test :", round(y_test.mean() * 100, 2)) # 22.13 

# ==========================================
# 2. APPLIQUER LES DÉCISIONS DE NETTOYAGE
# ==========================================


# Création des nouvelles variables
def creer_variables(df):

    df = df.copy()

    # Statuts du plus récent au plus ancien
    pay = ["PAY_0", "PAY_2", "PAY_3",
           "PAY_4", "PAY_5", "PAY_6"]

    # Nombre de mois avec un retard
    df["nb_mois_retard"] = (df[pay] > 0).sum(axis=1)

    # Nombre de mois depuis le dernier retard
    # 0 = septembre, 1 = août, ..., 5 = avril
    # 6 = aucun retard observé
    df["mois_depuis_retard"] = 6

    for i, variable in enumerate(pay):
        condition = (
            (df["mois_depuis_retard"] == 6)
            & (df[variable] > 0)
        )
        df.loc[condition, "mois_depuis_retard"] = i

        df["nb_retards_consecutifs"] = 0

        for variable in pay:
            condition = (
                (df["nb_retards_consecutifs"] == pay.index(variable)) & (df[variable] > 0))
        df.loc[condition, "nb_retards_consecutifs"] += 1

         # Moyenne des trois derniers mois (juillet à septembre)
        solde_recent = df[["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]].mean(axis=1)

         # Moyenne des trois premiers mois (avril à juin)
        solde_ancien = df[["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]].mean(axis=1)

        # Différence entre les deux périodes
        df["evolution_solde_moyen"] = solde_recent - solde_ancien

    return df


# Application aux trois ensembles
X_train = creer_variables(X_train)
X_val = creer_variables(X_val)
X_test = creer_variables(X_test)

# Vérification
print(X_train[
    ["nb_mois_retard", "mois_depuis_retard", "nb_retards_consecutifs", "evolution_solde_moyen"]
].head())

# Création de trois indicateurs :
# - nb_mois_retard : fréquence des retards sur six mois.
# - mois_depuis_retard : récence du dernier retard.
#   La valeur 6 signifie aucun retard observé.
# - nb_retards_consecutifs :
#   Nombre de mois consécutifs avec retard jusqu'en septembre.
#   Permet de mesurer la persistance des retards récents.
# - evolution_solde_moyen :
#   Différence entre le solde moyen des 3 derniers mois
#   et celui des 3 premiers mois.
#   Permet d'identifier une augmentation ou une diminution
#   du solde du client.
