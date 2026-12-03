# ==========================================
# IMPORTATION DES LIBRAIRIES
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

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

    # 1. Nombre de mois avec un retard
    df["nb_mois_retard"] = (df[pay] > 0).sum(axis=1)

    # 2. Nombre de mois depuis le dernier retard
    # 0 = septembre, ..., 5 = avril, 6 = aucun retard
    df["mois_depuis_retard"] = 6

    for i, variable in enumerate(pay):
        condition = (
            (df["mois_depuis_retard"] == 6)
            & (df[variable] > 0)
        )
        df.loc[condition, "mois_depuis_retard"] = i

    # 3. Nombre de retards consécutifs jusqu'en septembre
    df["nb_retards_consecutifs"] = 0

    retard_continu = pd.Series(True, index=df.index)

    for variable in pay:
        retard_continu = retard_continu & (df[variable] > 0)
        df["nb_retards_consecutifs"] += retard_continu.astype(int)

    # 4. Evolution du solde moyen
    # Moyenne des trois derniers mois (juillet à septembre)
    solde_recent = df[
        ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]
    ].mean(axis=1)

    # Moyenne des trois premiers mois (avril à juin)
    solde_ancien = df[
        ["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    ].mean(axis=1)

    df["evolution_solde_moyen"] = solde_recent - solde_ancien

    # 5. Ratio de paiement global
    total_paiements = 0
    total_releves = 0

    for i in range(1, 6):
        paiement = df[f"PAY_AMT{i}"]
        releve = df[f"BILL_AMT{i+1}"]

        # Conserver uniquement les mois avec relevé positif
        total_paiements += paiement.where(releve > 0, 0)
        total_releves += releve.where(releve > 0, 0)

    # NaN si aucun relevé précédent positif
    df["ratio_paiement_global"] = (
        total_paiements / total_releves.where(total_releves > 0)
    )

    # 6. Ratio entre le dernier solde et le plafond
    df["ratio_solde_plafond"] = (
        df["BILL_AMT1"] / df["LIMIT_BAL"]
    )

    return df


# Application aux trois ensembles
X_train = creer_variables(X_train)
X_val = creer_variables(X_val)
X_test = creer_variables(X_test)



# Verification des nouvelles variables

nouvelles_variables = [
    "nb_mois_retard",
    "mois_depuis_retard",
    "nb_retards_consecutifs",
    "evolution_solde_moyen",
    "ratio_paiement_global",
    "ratio_solde_plafond"
]

# Statistiques descriptives sur l'entraînement
print(X_train[nouvelles_variables].describe().round(2).T)

# Nombre de valeurs manquantes
print("\nValeurs manquantes :")
print(X_train[nouvelles_variables].isna().sum())

# Vérification des valeurs non calculables ou infinies
print("\nRatios :")
for variable in ["ratio_paiement_global", "ratio_solde_plafond"]:
    print("\n", variable)
    print(X_train[variable].quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1]))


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
# - ratio_paiement_global :
#   Compare les paiements aux relevés précédents sur cinq mois.
#   Hypothèse : des paiements faibles relativement aux soldes
#   pourraient être associés à un risque de défaut plus élevé.
#   Seuls les mois avec un relevé positif sont retenus.
# - ratio_solde_plafond :
#   Compare le solde de septembre au plafond autorisé.
#   Hypothèse : un solde proche du plafond pourrait être associé
#   à un risque de défaut plus élevé.



# ====================================================
# 3. choisir les variables utilisées par les modèles
# ====================================================

# VARIABLES PERSONNELLES :
# SEX, AGE, EDUCATION et MARRIAGE peuvent présenter un intérêt prédictif,
# mais leur utilisation comporte des risques de discrimination.
#
# DECISION :
# Comparer les performances des modèles avec et sans ces variables
# pour mesurer leur apport à la prédiction du défaut de paiement.
# Analyser également les erreurs selon les groupes de clients
# afin d'identifier d'éventuelles différences de traitement.
# Ces analyses permettront de justifier leur pertinence statistique
# et de discuter de leur utilisation, sans suffire à garantir
# l'absence de discrimination ou la conformité réglementaire.


# TRAITEMENT DES CODES NON DOCUMENTES :
#
# EDUCATION et MARRIAGE :
# Les modalités non documentées représentent une très faible
# proportion des observations et ne sont pas surreprésentées
# parmi les clients en défaut de paiement.
# Décision : les regrouper avec la catégorie "Autre"
# afin de conserver les observations et de simplifier les variables.
#
# PAY_x :
# Les codes -2 et -1 présentent des comportements de remboursement
# relativement similaires, contrairement au code 0, associé à
# des paiements faibles par rapport au relevé précédent.
# Décision : regrouper -2 avec -1 et conserver 0 séparément.
#
# La signification exacte des codes -2 et 0 reste incertaine.
# Une validation auprès des experts métier serait nécessaire
# pour confirmer leur interprétation.

# VARIABLES FINANCIERES :
# Les variables LIMIT_BAL, BILL_AMT et PAY_AMT présentent
# des valeurs nulles, négatives ou parfois très élevées.
# Ces valeurs peuvent correspondre à des situations financières
# réelles et ne constituent pas nécessairement des anomalies.
#
# DECISION :
# Conserver toutes les valeurs, car aucune erreur certaine
# n'a été identifiée. Elles peuvent apporter des informations
# utiles pour prédire le défaut de paiement.



# OBSERVATIONS :
# - Les indicateurs de retard sont cohérents :
#   leurs valeurs sont comprises entre 0 et 6.
# - evolution_solde_moyen présente une médiane de +648 NT$,
#   avec des variations parfois importantes.
# - ratio_solde_plafond présente une médiane de 0,31.
#   Les valeurs négatives ou supérieures à 1 sont possibles.
# - ratio_paiement_global présente 4,8 % de valeurs
#   non calculables et un maximum de 129,71,
#   contre seulement 1,26 au 99e percentile.
#
# DECISIONS :
# Nous conservons les trois indicateurs de retard,
# evolution_solde_moyen et ratio_solde_plafond.
# Ces variables sont interprétables et ne présentent
# pas de problème majeur nécessitant leur exclusion.
#
# Nous excluons ratio_paiement_global en raison
# de ses valeurs non calculables, de ses valeurs extrêmes
# et de son interprétation financière moins fiable.
#
# Les cinq variables retenues seront testées lors
# de la modélisation pour vérifier leur apport prédictif.

# ==========================================
# 4.RECODAGE DES MODALITES
# ==========================================

def recoder_variables(df):
    df = df.copy()

    # Regroupement des niveaux d'études non documentés
    df["EDUCATION"] = df["EDUCATION"].replace({
        0: 4, 5: 4, 6: 4
    })

    # Regroupement des situations familiales non documentées
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # Regroupement des statuts -2 et -1
    pay = ["PAY_0", "PAY_2", "PAY_3",
           "PAY_4", "PAY_5", "PAY_6"]

    df[pay] = df[pay].replace(-2, -1)

    # Suppression du ratio non retenu
    df = df.drop(columns=["ratio_paiement_global"],
                 errors="ignore")

    return df


# Application aux trois ensembles
X_train = recoder_variables(X_train)
X_val = recoder_variables(X_val)
X_test = recoder_variables(X_test)


from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Variables catégorielles
variables_cat = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

# Toutes les autres variables sont quantitatives
variables_num = [
    col for col in X_train.columns
    if col not in variables_cat
]

# Préparation des données
preprocesseur = ColumnTransformer(
    transformers=[
        ("numerique", StandardScaler(), variables_num),
        ("categorielle", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), variables_cat)
    ]
)

# Apprentissage des transformations sur l'entraînement
X_train_prep = preprocesseur.fit_transform(X_train)

# Application des mêmes transformations
X_val_prep = preprocesseur.transform(X_val)
X_test_prep = preprocesseur.transform(X_test)


# PREPARATION DES DONNEES :
#
# Les modalités non documentées d'EDUCATION et MARRIAGE
# sont regroupées avec "Autre", conformément aux décisions
# prises après l'exploration.
# Pour PAY_x, les codes -2 et -1 sont regroupés car leurs
# comportements de paiement sont relativement similaires.
# Le code 0 reste distinct.
#
# Les variables catégorielles sont encodées par One-Hot Encoding
# pour éviter d'imposer un ordre numérique artificiel.
#
# Les variables quantitatives sont standardisées afin de
# faciliter l'apprentissage des modèles sensibles à l'échelle.
#
# Les transformations sont ajustées uniquement sur
# l'entraînement puis appliquées à la validation et au test
# pour éviter toute fuite d'information.


# ==========================================
# MODELISATION
# ==========================================

# ==========================================
# 1. REGRESSION LOGISTIQUE
# ==========================================

# Vérification des dimensions
print("Entraînement :", X_train_prep.shape)
print("Validation :", X_val_prep.shape)

# Vérification des valeurs manquantes
print("Valeurs manquantes entraînement :",
      pd.isna(X_train_prep).sum())

print("Valeurs manquantes validation :",
      pd.isna(X_val_prep).sum())


# Création du modèle
modele_logistique = LogisticRegression(
    max_iter=1000
)

# Entraînement sur les données d'entraînement
modele_logistique.fit(X_train_prep, y_train)


# Prédiction de la classe (0 ou 1)
y_pred_log = modele_logistique.predict(X_val_prep)

# Prédiction de la probabilité de défaut
y_proba_log = modele_logistique.predict_proba(
    X_val_prep
)[:, 1]

# Affichage des 10 premières prédictions
resultats_log = pd.DataFrame({
    "Réel": y_val.to_numpy(),
    "Prédiction": y_pred_log,
    "Probabilité défaut": y_proba_log
})

print(resultats_log.head(10).round(3))


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# Matrice de confusion
print("Matrice de confusion :")
print(confusion_matrix(y_val, y_pred_log))

# Précision, rappel et F1-score
print("\nRapport de classification :")
print(classification_report(y_val, y_pred_log))

# Évaluation des probabilités prédites
print("ROC-AUC :",
      round(roc_auc_score(y_val, y_proba_log), 3))

print("PR-AUC :",
      round(average_precision_score(y_val, y_proba_log), 3))


# REGRESSION LOGISTIQUE :
#
# Nous commençons par une régression logistique car
# notre variable cible est binaire (défaut ou non).
#
# Ce modèle est simple à interpréter et servira
# de référence pour comparer les autres algorithmes.
#
# Le modèle est entraîné sur les données d'entraînement
# après encodage et standardisation.
#
# Les prédictions sont réalisées sur la validation,
# sans utiliser le jeu de test.
#
# Nous évaluons les performances avec la matrice
# de confusion, la précision, le rappel, le F1-score,
# la ROC-AUC et la PR-AUC.
#
# Nous conservons pour commencer le seuil de 0,5
# et les paramètres standards du modèle.


# RESULTATS DE LA REGRESSION LOGISTIQUE :
#
# Le modèle obtient une accuracy de 81 %, mais cette
# métrique doit être relativisée car seulement 22 %
# des clients présentent un défaut de paiement.
#
# La précision de la classe 1 est de 65 % :
# parmi les clients signalés comme risqués,
# environ 65 % font réellement défaut.
#
# Le rappel est de 34 % : seuls 338 défauts sur 995
# sont détectés. Le modèle manque donc 657 défauts.
#
# La ROC-AUC (0,772) et la PR-AUC (0,539) montrent
# que le modèle possède une capacité de discrimination.
#
# CONCLUSION :
# La régression logistique constitue un premier modèle
# de référence intéressant, mais son rappel est faible
# avec le seuil de classification de 0,5.
#
# Nous comparerons ensuite ses performances à celles
# de modèles plus complexes et étudierons l'effet
# d'un ajustement du seuil.


# ==========================================
# REGRESSION LOGISTIQUE SANS VARIABLES PERSONNELLES
# ==========================================

# Variables personnelles à exclure
variables_perso = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

# Création des ensembles sans ces variables
X_train_sans = X_train.drop(columns=variables_perso)
X_val_sans = X_val.drop(columns=variables_perso)

# Vérification
print("Avec variables personnelles :", X_train.shape)
print("Sans variables personnelles :", X_train_sans.shape)


# Variables catégorielles restantes
variables_cat_sans = [
    col for col in variables_cat
    if col not in variables_perso
]

# Variables quantitatives restantes
variables_num_sans = [
    col for col in X_train_sans.columns
    if col not in variables_cat_sans
]

# Prétraitement sans variables personnelles
preprocesseur_sans = ColumnTransformer(
    transformers=[
        ("numerique", StandardScaler(), variables_num_sans),
        ("categorielle", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), variables_cat_sans)
    ]
)

# Ajustement sur l'entraînement uniquement
X_train_sans_prep = preprocesseur_sans.fit_transform(
    X_train_sans
)

# Application à la validation
X_val_sans_prep = preprocesseur_sans.transform(
    X_val_sans
)

print("Entraînement :", X_train_sans_prep.shape)
print("Validation :", X_val_sans_prep.shape)


# Création du modèle sans variables personnelles
modele_logistique_sans = LogisticRegression(
    max_iter=1000
)

# Entraînement
modele_logistique_sans.fit(
    X_train_sans_prep,
    y_train
)

# Prédictions sur la validation
y_pred_log_sans = modele_logistique_sans.predict(
    X_val_sans_prep
)

# Probabilités de défaut
y_proba_log_sans = modele_logistique_sans.predict_proba(
    X_val_sans_prep
)[:, 1]


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Fonction pour calculer les performances
def evaluer_modele(nom, y_pred, y_proba):
    return {
        "Modèle": nom,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Précision": precision_score(y_val, y_pred, zero_division=0),
        "Rappel": recall_score(y_val, y_pred, zero_division=0),
        "F1-score": f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, y_proba),
        "PR-AUC": average_precision_score(y_val, y_proba)
    }

# Comparaison des deux modèles
comparaison_log = pd.DataFrame([
    evaluer_modele(
        "Avec variables personnelles",
        y_pred_log,
        y_proba_log
    ),
    evaluer_modele(
        "Sans variables personnelles",
        y_pred_log_sans,
        y_proba_log_sans
    )
])

print(comparaison_log.round(3).to_string(index=False))

# Matrice de confusion du deuxième modèle
print("\nMatrice de confusion - Sans variables personnelles :")
print(confusion_matrix(y_val, y_pred_log_sans))


# REGRESSION LOGISTIQUE SANS VARIABLES PERSONNELLES :
#
# Nous entraînons une seconde régression logistique
# en excluant SEX, AGE, EDUCATION et MARRIAGE.
#
# L'objectif est de mesurer l'apport prédictif
# de ces caractéristiques dans notre premier modèle.
#
# Les deux modèles sont entraînés avec les mêmes
# observations et les mêmes paramètres.
# Ils sont évalués sur le même jeu de validation
# afin de permettre une comparaison équitable.
#
# Les résultats permettront de déterminer si
# l'utilisation des variables personnelles améliore
# significativement les performances prédictives.
#
# La décision finale sera prise après comparaison
# des différents algorithmes et analyse des erreurs
# entre groupes de clients.


# COMPARAISON DES REGRESSIONS LOGISTIQUES :
#
# Les performances sont presque identiques avec
# et sans les variables personnelles.
#
# L'accuracy reste à 81,4 % dans les deux cas.
# Sans ces variables, la précision passe de 65,1 %
# à 65,3 % et le rappel de 34,0 % à 34,3 %.
#
# Le modèle sans variables personnelles détecte
# 341 défauts contre 338 pour le modèle complet,
# avec le même nombre de faux positifs (181).
#
# La ROC-AUC et la PR-AUC diminuent très légèrement
# (0,772 à 0,771 et 0,539 à 0,535).
#
# CONCLUSION :
# Les variables personnelles n'apportent pas de gain
# prédictif important à la régression logistique.
#
# Un modèle sans ces variables semble donc envisageable,
# mais cette observation doit être vérifiée avec
# les autres algorithmes et l'analyse des erreurs
# entre groupes.


# ==========================================
# RANDOM FOREST AVEC VARIABLES PERSONNELLES
# ==========================================

from sklearn.ensemble import RandomForestClassifier

# Création du modèle
rf_avec = RandomForestClassifier(
    n_estimators=200,
    random_state=1,
    n_jobs=-1
)

# Entraînement
rf_avec.fit(X_train_prep, y_train)

# Prédictions sur la validation
y_pred_rf_avec = rf_avec.predict(X_val_prep)

# Probabilités de défaut
y_proba_rf_avec = rf_avec.predict_proba(
    X_val_prep
)[:, 1]


# ==========================================
# RANDOM FOREST SANS VARIABLES PERSONNELLES
# ==========================================

# Création du modèle
rf_sans = RandomForestClassifier(
    n_estimators=200,
    random_state=1,
    n_jobs=-1
)

# Entraînement
rf_sans.fit(X_train_sans_prep, y_train)

# Prédictions sur la validation
y_pred_rf_sans = rf_sans.predict(X_val_sans_prep)

# Probabilités de défaut
y_proba_rf_sans = rf_sans.predict_proba(
    X_val_sans_prep
)[:, 1]



# ==========================================
# COMPARAISON DES RANDOM FOREST
# ==========================================

comparaison_rf = pd.DataFrame([
    evaluer_modele(
        "RF avec variables personnelles",
        y_pred_rf_avec,
        y_proba_rf_avec
    ),
    evaluer_modele(
        "RF sans variables personnelles",
        y_pred_rf_sans,
        y_proba_rf_sans
    )
])

print(comparaison_rf.round(3).to_string(index=False))

# Matrices de confusion
print("\nMatrice de confusion - RF avec variables personnelles")
print(confusion_matrix(y_val, y_pred_rf_avec))

print("\nMatrice de confusion - RF sans variables personnelles")
print(confusion_matrix(y_val, y_pred_rf_sans))


# ==========================================
# RANDOM FOREST : ANALYSE DES RESULTATS
# ==========================================

# CHOIX DU MODELE :
# La Random Forest permet de prendre en compte des relations
# non linéaires et des interactions entre les variables,
# contrairement à la régression logistique classique.
# Nous utilisons 200 arbres, sans optimisation des
# hyperparamètres pour cette première comparaison.
#
# Deux versions sont entraînées pour évaluer l'apport
# des variables personnelles (SEX, AGE, EDUCATION, MARRIAGE).
#
# RESULTATS AVEC VARIABLES PERSONNELLES :
# Accuracy = 81,6 %, précision = 63,7 %, rappel = 39,3 %.
# Le modèle détecte 391 défauts sur 995, mais en manque 604.
# Il génère également 223 fausses alertes.
# ROC-AUC = 0,762 et PR-AUC = 0,537.
#
# RESULTATS SANS VARIABLES PERSONNELLES :
# Accuracy = 80,8 %, précision = 60,9 %, rappel = 37,3 %.
# Le modèle détecte 371 défauts sur 995 et en manque 624.
# Il génère 238 fausses alertes.
# ROC-AUC = 0,759 et PR-AUC = 0,523.
#
# COMPARAISON :
# Les variables personnelles améliorent légèrement
# les performances de la Random Forest.
# Leur présence permet de détecter 20 défauts supplémentaires
# tout en réduisant de 15 le nombre de fausses alertes.
# Les différences de ROC-AUC et de PR-AUC restent faibles.
#
# COMPARAISON AVEC LA REGRESSION LOGISTIQUE :
# La Random Forest avec variables personnelles améliore
# le rappel (39,3 % contre 34,0 %) et le F1-score
# (0,486 contre 0,446) au seuil de 0,5.
# En revanche, sa ROC-AUC (0,762) et sa PR-AUC (0,537)
# sont légèrement inférieures à celles de la régression
# logistique (0,772 et 0,539).
#
# CONCLUSION :
# La Random Forest détecte davantage de défauts au seuil
# de 0,5, mais sa capacité globale de discrimination
# n'est pas supérieure à celle de la régression logistique.
#
# Les variables personnelles semblent apporter un léger
# gain prédictif à la Random Forest, contrairement à ce
# qui avait été observé pour la régression logistique.
# Ce gain reste limité et ne justifie pas, à lui seul,
# leur utilisation dans un contexte bancaire.
#
# Nous conservons les deux versions pour la comparaison
# avec le Gradient Boosting, avant l'optimisation
# des modèles et l'ajustement du seuil de classification.


# ==========================================
# GRADIENT BOOSTING AVEC VARIABLES PERSONNELLES
# ==========================================

from sklearn.ensemble import GradientBoostingClassifier

# Création du modèle
gb_avec = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=1
)

# Entraînement
gb_avec.fit(X_train_prep, y_train)

# Prédictions sur la validation
y_pred_gb_avec = gb_avec.predict(X_val_prep)

# Probabilités de défaut
y_proba_gb_avec = gb_avec.predict_proba(
    X_val_prep
)[:, 1]

# ==========================================
# GRADIENT BOOSTING SANS VARIABLES PERSONNELLES
# ==========================================

# Création du modèle
gb_sans = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=1
)

# Entraînement
gb_sans.fit(X_train_sans_prep, y_train)

# Prédictions sur la validation
y_pred_gb_sans = gb_sans.predict(X_val_sans_prep)

# Probabilités de défaut
y_proba_gb_sans = gb_sans.predict_proba(
    X_val_sans_prep
)[:, 1]

# ==========================================
# COMPARAISON DES GRADIENT BOOSTING
# ==========================================

comparaison_gb = pd.DataFrame([
    evaluer_modele(
        "GB avec variables personnelles",
        y_pred_gb_avec,
        y_proba_gb_avec
    ),
    evaluer_modele(
        "GB sans variables personnelles",
        y_pred_gb_sans,
        y_proba_gb_sans
    )
])

print(comparaison_gb.round(3).to_string(index=False))

# Matrices de confusion
print("\nMatrice de confusion - GB avec variables personnelles")
print(confusion_matrix(y_val, y_pred_gb_avec))

print("\nMatrice de confusion - GB sans variables personnelles")
print(confusion_matrix(y_val, y_pred_gb_sans))

# ==========================================
# GRADIENT BOOSTING : ANALYSE DES RESULTATS
# ==========================================

# CHOIX DU MODELE :
# Le Gradient Boosting permet de modéliser des relations
# non linéaires et des interactions entre les variables.
# Contrairement à la Random Forest, les arbres sont
# construits successivement pour corriger les erreurs
# des modèles précédents.
#
# Nous utilisons 100 arbres, un learning_rate de 0,1
# et une profondeur maximale de 3, sans optimisation
# des hyperparamètres à ce stade.
#
# Deux versions sont entraînées afin de mesurer l'apport
# des variables personnelles (SEX, AGE, EDUCATION, MARRIAGE).
#
# RESULTATS AVEC VARIABLES PERSONNELLES :
# Accuracy = 81,6 %, précision = 65,3 %, rappel = 36,1 %.
# Le modèle détecte 359 défauts sur 995, mais en manque 636.
# Il génère également 191 fausses alertes.
# ROC-AUC = 0,781 et PR-AUC = 0,554.
#
# RESULTATS SANS VARIABLES PERSONNELLES :
# Accuracy = 81,7 %, précision = 65,7 %, rappel = 35,9 %.
# Le modèle détecte 357 défauts sur 995 et en manque 638.
# Il génère 186 fausses alertes.
# ROC-AUC = 0,778 et PR-AUC = 0,553.
#
# COMPARAISON AVEC ET SANS VARIABLES PERSONNELLES :
# Les deux modèles présentent des performances
# pratiquement identiques.
#
# Avec les variables personnelles, le modèle détecte
# seulement 2 défauts supplémentaires, mais génère
# également 5 fausses alertes supplémentaires.
#
# La ROC-AUC et la PR-AUC sont très légèrement
# supérieures avec les variables personnelles.
# Ces écarts restent toutefois trop faibles pour
# conclure à un réel avantage de leur utilisation.
#
# COMPARAISON AVEC LES AUTRES ALGORITHMES :
# Le Gradient Boosting avec variables personnelles
# obtient la meilleure ROC-AUC (0,781) et la meilleure
# PR-AUC (0,554) des six modèles testés.
#
# Son rappel (36,1 %) est supérieur à celui de la
# régression logistique avec variables personnelles
# (34,0 %), mais inférieur à celui de la Random Forest
# (39,3 %) au seuil de classification de 0,5.
#
# Cela montre qu'un meilleur classement des clients
# selon leur risque ne signifie pas nécessairement
# une meilleure détection des défauts au seuil de 0,5.
#
# CONCLUSION :
# Le Gradient Boosting présente les meilleures performances
# globales de discrimination parmi les modèles testés,
# mais son rappel reste faible avec le seuil de 0,5.
#
# Les variables personnelles n'apportent qu'un gain
# prédictif très limité. Un modèle sans ces variables
# semble donc particulièrement intéressant à conserver.
#
# Nous poursuivrons avec la comparaison et l'optimisation
# des modèles les plus prometteurs, puis l'ajustement
# du seuil de classification afin de mieux détecter
# les clients susceptibles de faire défaut.


# ==========================================
# COMPARAISON DES SIX MODELES
# ==========================================

# Regrouper les résultats
comparaison_modeles = pd.concat(
    [comparaison_log, comparaison_rf, comparaison_gb],
    ignore_index=True
)

# Afficher les modèles classés par PR-AUC décroissante
print("\nClassement des six modèles :")
print(
    comparaison_modeles
    .sort_values("PR-AUC", ascending=False)
    .round(3)
    .to_string(index=False)
)

# Comparaison de l'apport des variables personnelles
comparaison_perso = pd.DataFrame({
    "Algorithme": [
        "Régression logistique",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Différence rappel": [
        comparaison_log.iloc[0]["Rappel"] - comparaison_log.iloc[1]["Rappel"],
        comparaison_rf.iloc[0]["Rappel"] - comparaison_rf.iloc[1]["Rappel"],
        comparaison_gb.iloc[0]["Rappel"] - comparaison_gb.iloc[1]["Rappel"]
    ],
    "Différence ROC-AUC": [
        comparaison_log.iloc[0]["ROC-AUC"] - comparaison_log.iloc[1]["ROC-AUC"],
        comparaison_rf.iloc[0]["ROC-AUC"] - comparaison_rf.iloc[1]["ROC-AUC"],
        comparaison_gb.iloc[0]["ROC-AUC"] - comparaison_gb.iloc[1]["ROC-AUC"]
    ],
    "Différence PR-AUC": [
        comparaison_log.iloc[0]["PR-AUC"] - comparaison_log.iloc[1]["PR-AUC"],
        comparaison_rf.iloc[0]["PR-AUC"] - comparaison_rf.iloc[1]["PR-AUC"],
        comparaison_gb.iloc[0]["PR-AUC"] - comparaison_gb.iloc[1]["PR-AUC"]
    ]
})

print("\nApport des variables personnelles (Avec - Sans) :")
print(comparaison_perso.round(3).to_string(index=False))


# ==========================================
# COMPARAISON DES SIX MODELES
# ==========================================

# OBJECTIF :
# Comparer trois algorithmes, avec et sans variables
# personnelles, pour identifier les modèles les plus
# prometteurs et mesurer l'apport de ces variables.
#
# COMPARAISON DES ALGORITHMES :
# Le Gradient Boosting obtient les meilleures ROC-AUC
# (0,781) et PR-AUC (0,554), ce qui suggère une meilleure
# capacité à classer les clients selon leur risque.
#
# La Random Forest avec variables personnelles présente
# le meilleur rappel (39,3 %) et F1-score (0,486) au
# seuil de 0,5, mais ses ROC-AUC et PR-AUC sont inférieures.
#
# La régression logistique reste intéressante comme
# modèle de référence simple et interprétable.
#
# APPORT DES VARIABLES PERSONNELLES :
# Pour la régression logistique, les performances sont
# quasiment identiques avec et sans ces variables.
#
# Pour la Random Forest, leur présence améliore le rappel
# de 2 points et la PR-AUC de 0,014.
#
# Pour le Gradient Boosting, leur apport est très faible :
# la PR-AUC passe de 0,553 à 0,554.
#
# CONCLUSION :
# Les variables personnelles apportent globalement
# un gain prédictif limité dans les modèles initiaux.
# Leur utilisation ne semble donc pas indispensable,
# notamment pour le Gradient Boosting.
#
# Le Gradient Boosting est le modèle le plus prometteur
# en matière de discrimination, tandis que la Random
# Forest présente le meilleur rappel au seuil de 0,5.
#
# DECISION :
# Nous retenons pour l'optimisation :
# - Gradient Boosting avec et sans variables personnelles ;
# - Random Forest avec variables personnelles ;
# - Régression logistique sans variables personnelles.
#
# Les différences observées restent modestes et devront
# être réévaluées après optimisation.
# Le seuil de classification sera également ajusté
# pour améliorer la détection des défauts.
#
# Les différences d'erreurs entre groupes seront étudiées
# avant toute décision définitive sur les variables
# personnelles. Le jeu de test reste inutilisé.


# ==========================================
# VERIFICATION DU SURAPPRENTISSAGE
# ==========================================

from sklearn.metrics import roc_auc_score, average_precision_score

def verifier_surapprentissage(nom, modele, X_train, X_val):

    # Probabilités prédites
    proba_train = modele.predict_proba(X_train)[:, 1]
    proba_val = modele.predict_proba(X_val)[:, 1]

    # ROC-AUC
    roc_train = roc_auc_score(y_train, proba_train)
    roc_val = roc_auc_score(y_val, proba_val)

    # PR-AUC
    pr_train = average_precision_score(y_train, proba_train)
    pr_val = average_precision_score(y_val, proba_val)

    return {
        "Modèle": nom,
        "ROC train": roc_train,
        "ROC val": roc_val,
        "Écart ROC": roc_train - roc_val,
        "PR train": pr_train,
        "PR val": pr_val,
        "Écart PR": pr_train - pr_val
    }


surapprentissage = pd.DataFrame([
    verifier_surapprentissage(
        "Logistique avec", modele_logistique,
        X_train_prep, X_val_prep
    ),
    verifier_surapprentissage(
        "Logistique sans", modele_logistique_sans,
        X_train_sans_prep, X_val_sans_prep
    ),
    verifier_surapprentissage(
        "RF avec", rf_avec,
        X_train_prep, X_val_prep
    ),
    verifier_surapprentissage(
        "RF sans", rf_sans,
        X_train_sans_prep, X_val_sans_prep
    ),
    verifier_surapprentissage(
        "GB avec", gb_avec,
        X_train_prep, X_val_prep
    ),
    verifier_surapprentissage(
        "GB sans", gb_sans,
        X_train_sans_prep, X_val_sans_prep
    )
])

print(surapprentissage.round(3).to_string(index=False))


# ==========================================
# ANALYSE DU SURAPPRENTISSAGE
# ==========================================

# OBJECTIF :
# Nous comparons les performances sur l'entraînement
# et la validation afin d'évaluer la capacité des
# modèles à généraliser à de nouvelles observations.
#
# Un écart important entre les deux ensembles peut
# indiquer un surapprentissage.

# REGRESSION LOGISTIQUE :
# Avec variables personnelles :
# ROC-AUC : 0,775 (train) contre 0,772 (validation).
# PR-AUC : 0,552 (train) contre 0,539 (validation).
#
# Sans variables personnelles :
# ROC-AUC : 0,772 (train) contre 0,771 (validation).
# PR-AUC : 0,549 (train) contre 0,535 (validation).
#
# Les écarts sont très faibles dans les deux cas.
# La régression logistique semble donc bien généraliser,
# sans signe important de surapprentissage.

# RANDOM FOREST :
# Avec variables personnelles :
# ROC-AUC : 1,000 (train) contre 0,762 (validation).
# PR-AUC : 1,000 (train) contre 0,537 (validation).
#
# Sans variables personnelles :
# ROC-AUC : 0,999 (train) contre 0,759 (validation).
# PR-AUC : 0,997 (train) contre 0,523 (validation).
#
# Les performances sont presque parfaites sur
# l'entraînement, mais nettement inférieures
# sur la validation.
#
# Cela indique un surapprentissage très important,
# quelle que soit la présence des variables personnelles.
# Les arbres sont probablement trop complexes et
# apprennent des particularités des données d'entraînement.

# GRADIENT BOOSTING :
# Avec variables personnelles :
# ROC-AUC : 0,809 (train) contre 0,781 (validation).
# PR-AUC : 0,605 (train) contre 0,554 (validation).
#
# Sans variables personnelles :
# ROC-AUC : 0,808 (train) contre 0,778 (validation).
# PR-AUC : 0,603 (train) contre 0,553 (validation).
#
# Les performances sont légèrement supérieures
# sur l'entraînement, mais les écarts restent modérés.
# Le Gradient Boosting semble donc relativement bien
# généraliser, avec un surapprentissage limité.

# CONCLUSION :
# La régression logistique présente les écarts les plus
# faibles entre entraînement et validation.
#
# La Random Forest présente un surapprentissage marqué,
# ce qui explique pourquoi ses excellentes performances
# sur l'entraînement ne se retrouvent pas en validation.
#
# Le Gradient Boosting offre un compromis intéressant :
# il présente les meilleures ROC-AUC et PR-AUC sur
# la validation, avec des écarts train/validation modérés.

# DECISIONS :
# - Conserver la régression logistique comme référence.
# - Privilégier le Gradient Boosting pour l'optimisation,
#   notamment sa version sans variables personnelles.
# - Tester une Random Forest moins complexe en limitant
#   la profondeur des arbres et en augmentant le nombre
#   minimal d'observations par feuille.
#
# Les performances seront à nouveau comparées après
# optimisation pour vérifier si le surapprentissage diminue.
#
# Le jeu de test reste inutilisé jusqu'à la sélection finale.


# ==========================================
# OPTIMISATION DES MODELES
# ==========================================

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

# Validation croisée stratifiée à 3 plis
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=1
)

# Variables personnelles
variables_perso = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

# Données sans variables personnelles
X_train_sans = X_train.drop(columns=variables_perso)
X_val_sans = X_val.drop(columns=variables_perso)

# Prétraitement intégré à la validation croisée
def creer_preprocesseur(X):

    cat = [col for col in variables_cat if col in X.columns]
    num = [col for col in X.columns if col not in cat]

    return ColumnTransformer(
        transformers=[
            ("numerique", StandardScaler(), num),
            ("categorielle", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ), cat)
        ]
    )


# Fonction commune d'optimisation
def optimiser_modele(nom, modele, parametres, X, n_iter=12):

    # Pipeline : prétraitement puis modèle
    pipeline = Pipeline([
        ("preprocesseur", creer_preprocesseur(X)),
        ("modele", modele)
    ])

    # Recherche des hyperparamètres
    recherche = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parametres,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=1,
        n_jobs=-1,
        refit=True
    )

    # Recherche sur l'entraînement uniquement
    recherche.fit(X, y_train)

    print("\n", nom)
    print("Meilleurs paramètres :")
    print(recherche.best_params_)

    print("Meilleure PR-AUC moyenne en validation croisée :",
          round(recherche.best_score_, 3))

    return recherche.best_estimator_


# ==========================================
# 1. GRADIENT BOOSTING SANS VARIABLES PERSONNELLES
# ==========================================

# Hyperparamètres à explorer
parametres_gb = {
    "modele__n_estimators": [100, 150, 200, 300],
    "modele__learning_rate": [0.03, 0.05, 0.1],
    "modele__max_depth": [2, 3],
    "modele__min_samples_leaf": [10, 20, 40],
    "modele__subsample": [0.8, 1.0]
}

# Optimisation
gb_sans_opt = optimiser_modele(
    nom="Gradient Boosting sans variables personnelles",
    modele=GradientBoostingClassifier(random_state=1),
    parametres=parametres_gb,
    X=X_train_sans,
    n_iter=12
)


# ==========================================
# 2. GRADIENT BOOSTING AVEC VARIABLES PERSONNELLES
# ==========================================

gb_avec_opt = optimiser_modele(
    nom="Gradient Boosting avec variables personnelles",
    modele=GradientBoostingClassifier(random_state=1),
    parametres=parametres_gb,
    X=X_train,
    n_iter=12
)


# ==========================================
# 3. RANDOM FOREST AVEC VARIABLES PERSONNELLES
# ==========================================

parametres_rf = {
    "modele__max_depth": [4, 6, 8, 12, 16],
    "modele__min_samples_split": [2, 10, 20],
    "modele__min_samples_leaf": [2, 5, 10, 20, 40],
    "modele__max_features": ["sqrt", 0.5]
}

rf_avec_opt = optimiser_modele(
    nom="Random Forest avec variables personnelles",
    modele=RandomForestClassifier(
        n_estimators=200,
        random_state=1,
        n_jobs=1
    ),
    parametres=parametres_rf,
    X=X_train,
    n_iter=15
)


# ==========================================
# 4. REGRESSION LOGISTIQUE SANS VARIABLES PERSONNELLES
# ==========================================

parametres_log = {
    "modele__C": [
        0.001, 0.005, 0.01, 0.05,
        0.1, 0.5, 1, 5, 10
    ]
}

log_sans_opt = optimiser_modele(
    nom="Régression logistique sans variables personnelles",
    modele=LogisticRegression(max_iter=2000),
    parametres=parametres_log,
    X=X_train_sans,
    n_iter=9
)


# ==========================================
# EVALUATION DES MODELES OPTIMISES
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

def evaluer_optimisation(nom, modele, X_tr, X_v):

    # Probabilités prédites
    proba_train = modele.predict_proba(X_tr)[:, 1]
    proba_val = modele.predict_proba(X_v)[:, 1]

    # Classes prédites au seuil de 0,5
    pred_val = (proba_val >= 0.5).astype(int)

    # Performances d'entraînement
    roc_train = roc_auc_score(y_train, proba_train)
    pr_train = average_precision_score(y_train, proba_train)

    # Performances de validation
    roc_val = roc_auc_score(y_val, proba_val)
    pr_val = average_precision_score(y_val, proba_val)

    # Matrice de confusion
    print("\n", nom)
    print(confusion_matrix(y_val, pred_val))

    return {
        "Modèle": nom,
        "Accuracy": accuracy_score(y_val, pred_val),
        "Précision": precision_score(y_val, pred_val, zero_division=0),
        "Rappel": recall_score(y_val, pred_val, zero_division=0),
        "F1-score": f1_score(y_val, pred_val, zero_division=0),
        "ROC train": roc_train,
        "ROC val": roc_val,
        "Écart ROC": roc_train - roc_val,
        "PR train": pr_train,
        "PR val": pr_val,
        "Écart PR": pr_train - pr_val
    }


# Tableau de comparaison
resultats_optimises = pd.DataFrame([
    evaluer_optimisation(
        "GB sans", gb_sans_opt,
        X_train_sans, X_val_sans
    ),
    evaluer_optimisation(
        "GB avec", gb_avec_opt,
        X_train, X_val
    ),
    evaluer_optimisation(
        "RF avec", rf_avec_opt,
        X_train, X_val
    ),
    evaluer_optimisation(
        "Logistique sans", log_sans_opt,
        X_train_sans, X_val_sans
    )
])

print("\nPERFORMANCES DES MODELES OPTIMISES")
print(
    resultats_optimises
    .sort_values("PR val", ascending=False)
    .round(3)
    .to_string(index=False)
)

# ==========================================
# COMPARAISON AVANT / APRES OPTIMISATION
# ==========================================

# Performances initiales
avant = pd.DataFrame({
    "Modèle": [
        "GB sans",
        "GB avec",
        "RF avec",
        "Logistique sans"
    ],
    "PR avant": [
        comparaison_gb.iloc[1]["PR-AUC"],
        comparaison_gb.iloc[0]["PR-AUC"],
        comparaison_rf.iloc[0]["PR-AUC"],
        comparaison_log.iloc[1]["PR-AUC"]
    ],
    "ROC avant": [
        comparaison_gb.iloc[1]["ROC-AUC"],
        comparaison_gb.iloc[0]["ROC-AUC"],
        comparaison_rf.iloc[0]["ROC-AUC"],
        comparaison_log.iloc[1]["ROC-AUC"]
    ]
})

# Association aux résultats optimisés
comparaison_optimisation = avant.merge(
    resultats_optimises[
        ["Modèle", "PR val", "ROC val", "Écart ROC", "Écart PR"]
    ],
    on="Modèle"
)

# Gains sur le jeu de validation
comparaison_optimisation["Gain PR"] = (
    comparaison_optimisation["PR val"]
    - comparaison_optimisation["PR avant"]
)

comparaison_optimisation["Gain ROC"] = (
    comparaison_optimisation["ROC val"]
    - comparaison_optimisation["ROC avant"]
)

print("\nCOMPARAISON AVANT / APRES")
print(
    comparaison_optimisation
    .round(3)
    .to_string(index=False)
)

# ==========================================
# OPTIMISATION : ANALYSE DES RESULTATS
# ==========================================

# METHODE :
# Nous avons optimisé quatre modèles avec RandomizedSearchCV
# et une validation croisée stratifiée à 3 plis.
# Le critère d'optimisation est la PR-AUC (average precision),
# adaptée à notre problème de classification déséquilibrée.
#
# Les prétraitements sont intégrés dans les pipelines
# pour éviter les fuites d'information entre les plis.
# Les modèles optimisés sont ensuite évalués sur le
# jeu de validation, non utilisé pendant la recherche.

# ==========================================
# 1. GRADIENT BOOSTING SANS VARIABLES PERSONNELLES
# ==========================================

# Meilleurs hyperparamètres :
# - n_estimators = 200
# - learning_rate = 0.05
# - max_depth = 3
# - min_samples_leaf = 20
# - subsample = 0.8
#
# PR-AUC moyenne en validation croisée : 0,561.
#
# Sur le jeu de validation :
# ROC-AUC = 0,779 et PR-AUC = 0,549.
# Le rappel est de 36,1 % et la précision de 65,3 %.
# Le modèle détecte 359 défauts sur 995 et en manque 636.
#
# La PR-AUC diminue légèrement par rapport au modèle
# initial (0,553 à 0,549), tandis que la ROC-AUC
# reste pratiquement identique.
#
# L'écart de ROC-AUC entre entraînement et validation
# est de 0,029 et celui de PR-AUC de 0,056.
# Le surapprentissage reste limité à modéré.
#
# CONCLUSION :
# L'optimisation n'améliore pas les performances sur
# notre jeu de validation. Le modèle initial reste
# donc une alternative intéressante à conserver.

# ==========================================
# 2. GRADIENT BOOSTING AVEC VARIABLES PERSONNELLES
# ==========================================

# Meilleurs hyperparamètres :
# - n_estimators = 300
# - learning_rate = 0.05
# - max_depth = 3
# - min_samples_leaf = 40
# - subsample = 0.8
#
# PR-AUC moyenne en validation croisée : 0,563.
#
# Sur le jeu de validation :
# ROC-AUC = 0,781 et PR-AUC = 0,553.
# Le rappel est de 36,8 % et la précision de 64,7 %.
# Le modèle détecte 366 défauts sur 995 et en manque 629.
#
# La PR-AUC diminue très légèrement après optimisation
# (0,554 à 0,553) et la ROC-AUC reste stable.
#
# L'écart de ROC-AUC entre entraînement et validation
# est de 0,037 et celui de PR-AUC de 0,064.
# Le surapprentissage reste modéré.
#
# CONCLUSION :
# L'optimisation n'apporte pas de gain notable sur
# la discrimination. Le rappel augmente légèrement,
# mais davantage de fausses alertes sont générées.
#
# Les performances restent très proches de celles
# du Gradient Boosting sans variables personnelles.

# ==========================================
# 3. RANDOM FOREST AVEC VARIABLES PERSONNELLES
# ==========================================

# Meilleurs hyperparamètres :
# - n_estimators = 200 (fixé avant la recherche)
# - max_depth = 12
# - min_samples_leaf = 10
# - min_samples_split = 20
# - max_features = "sqrt"
#
# PR-AUC moyenne en validation croisée : 0,561.
#
# Sur le jeu de validation :
# ROC-AUC = 0,778 et PR-AUC = 0,552.
# Le rappel est de 35,8 % et la précision de 65,1 %.
# Le modèle détecte 356 défauts sur 995 et en manque 639.
#
# L'optimisation améliore la ROC-AUC de 0,762 à 0,778
# et la PR-AUC de 0,537 à 0,552.
#
# Le surapprentissage diminue fortement :
# - Ecart ROC-AUC : 0,238 avant contre 0,094 après.
# - Ecart PR-AUC : 0,463 avant contre 0,151 après.
#
# La limitation de la complexité des arbres permet
# donc d'améliorer la généralisation du modèle.
# Cependant, les écarts restent importants et un
# certain surapprentissage persiste.
#
# Le rappel diminue de 39,3 % à 35,8 % au seuil de 0,5,
# malgré l'amélioration de la capacité de discrimination.
#
# CONCLUSION :
# L'optimisation est bénéfique à la Random Forest,
# mais le modèle reste moins stable que les autres.
# Ses performances en validation deviennent néanmoins
# proches de celles du Gradient Boosting.

# ==========================================
# 4. REGRESSION LOGISTIQUE SANS VARIABLES PERSONNELLES
# ==========================================

# Meilleur hyperparamètre : C = 0.5.
# PR-AUC moyenne en validation croisée : 0,542.
#
# Sur le jeu de validation :
# ROC-AUC = 0,772 et PR-AUC = 0,536.
# Le rappel est de 34,3 % et la précision de 65,2 %.
# Le modèle détecte 341 défauts sur 995 et en manque 654.
#
# Les performances sont presque identiques à celles
# du modèle initial.
#
# L'écart de ROC-AUC entre entraînement et validation
# est quasiment nul, et celui de PR-AUC est de 0,014.
# Aucun surapprentissage important n'est observé.
#
# CONCLUSION :
# La régression logistique reste stable et présente
# une bonne capacité de généralisation.
# L'optimisation apporte toutefois très peu de gain.
# Elle reste un modèle de référence intéressant
# grâce à sa simplicité et son interprétabilité.

# ==========================================
# 5. COMPARAISON DES MODELES OPTIMISES
# ==========================================

# Le Gradient Boosting avec variables personnelles
# présente la meilleure PR-AUC (0,553) et la meilleure
# ROC-AUC (0,781) parmi les modèles optimisés.
#
# La Random Forest optimisée obtient une PR-AUC de 0,552,
# très proche du Gradient Boosting, mais présente encore
# un surapprentissage plus important.
#
# Le Gradient Boosting sans variables personnelles
# obtient une PR-AUC de 0,549, légèrement inférieure,
# mais sans utiliser les caractéristiques personnelles.
#
# La régression logistique est moins performante
# en PR-AUC (0,536), mais reste la plus stable.

# ==========================================
# 6. DECISIONS POUR LA SUITE
# ==========================================

# L'optimisation ne conduit pas systématiquement
# à une amélioration sur le jeu de validation.
# Il est donc important de conserver également les
# performances des modèles initiaux.
#
# Le Gradient Boosting reste le candidat principal,
# en particulier sa version sans variables personnelles
# dont les performances sont proches de la version complète.
#
# La Random Forest optimisée constitue une alternative,
# mais son surapprentissage résiduel doit être considéré.
#
# La régression logistique est conservée comme référence.
#
# Nous devrons ensuite étudier l'ajustement du seuil
# de classification afin d'améliorer la détection des
# défauts, tout en maîtrisant les fausses alertes.
#
# Les performances selon les groupes seront également
# analysées avant de sélectionner le modèle final.
#
# Le jeu de test reste inutilisé jusqu'à l'évaluation finale.


# ==========================================
# 1. ETUDE DU SEUIL DE CLASSIFICATION
# ==========================================

# Probabilités de défaut sur la validation
probabilites_modeles = {
    "GB sans": gb_sans.predict_proba(
        X_val_sans_prep
    )[:, 1],

    "GB avec": gb_avec.predict_proba(
        X_val_prep
    )[:, 1],

    "RF optimisée": rf_avec_opt.predict_proba(
        X_val
    )[:, 1],

    "Logistique sans": modele_logistique_sans.predict_proba(
        X_val_sans_prep
    )[:, 1]
}

# ==========================================
# 2. COMPARAISON DES SEUILS
# ==========================================

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Seuils à étudier
seuils = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

resultats_seuils = []

for nom, probabilites in probabilites_modeles.items():

    for seuil in seuils:

        # Classification selon le seuil choisi
        predictions = (probabilites >= seuil).astype(int)

        # Matrice de confusion
        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        resultats_seuils.append({
            "Modèle": nom,
            "Seuil": seuil,
            "Précision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Rappel": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

# Tableau des résultats
comparaison_seuils = pd.DataFrame(resultats_seuils)

print(
    comparaison_seuils
    .round(3)
    .to_string(index=False)
)

# ==========================================
# 3. GRAPHIQUE : PRECISION ET RAPPEL
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for nom in comparaison_seuils["Modèle"].unique():

    donnees = comparaison_seuils[
        comparaison_seuils["Modèle"] == nom
    ]

    # Evolution du rappel
    axes[0].plot(
        donnees["Seuil"],
        donnees["Rappel"],
        marker="o",
        label=nom
    )

    # Evolution de la précision
    axes[1].plot(
        donnees["Seuil"],
        donnees["Précision"],
        marker="o",
        label=nom
    )

axes[0].set_title("Evolution du rappel selon le seuil")
axes[0].set_xlabel("Seuil")
axes[0].set_ylabel("Rappel")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Evolution de la précision selon le seuil")
axes[1].set_xlabel("Seuil")
axes[1].set_ylabel("Précision")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ==========================================
# 4. COMPARAISON AU SEUIL DE 0.30
# ==========================================

comparaison_030 = comparaison_seuils[
    comparaison_seuils["Seuil"] == 0.30
]

print("\nCOMPARAISON DES MODELES AU SEUIL DE 0.30")
print(
    comparaison_030
    .sort_values("Rappel", ascending=False)
    .round(3)
    .to_string(index=False)
)


# ==========================================
# ANALYSE DES SEUILS DE CLASSIFICATION
# ==========================================

# OBJECTIF :
# Nous étudions plusieurs seuils pour améliorer
# la détection des clients en défaut de paiement.
#
# RESULTATS :
# Le seuil initial de 0,5 entraîne un rappel faible
# pour l'ensemble des modèles (environ 34 à 36 %
# pour les modèles retenus).
#
# En diminuant le seuil, le rappel augmente,
# mais le nombre de faux positifs augmente également.
#
# GRADIENT BOOSTING SANS VARIABLES PERSONNELLES :
# Au seuil de 0,5, le modèle détecte 357 défauts
# sur 995, avec 186 fausses alertes.
#
# Au seuil de 0,3, il détecte 532 défauts
# avec 440 fausses alertes.
# Le rappel passe de 35,9 % à 53,5 % et le
# F1-score de 0,464 à 0,541.
#
# Au seuil de 0,25, le rappel atteint 60,4 %,
# mais le nombre de fausses alertes monte à 631.
#
# COMPARAISON DES MODELES AU SEUIL DE 0,3 :
# La Random Forest optimisée obtient le meilleur
# rappel (55,1 %), mais génère 471 fausses alertes.
#
# Le Gradient Boosting avec variables personnelles
# obtient le meilleur F1-score (0,551).
#
# Le Gradient Boosting sans variables personnelles
# présente des performances proches :
# rappel = 53,5 % et F1-score = 0,541.
#
# CONCLUSION :
# L'ajustement du seuil améliore nettement la détection
# des défauts, mais augmente les fausses alertes.
#
# Les seuils de 0,25 et 0,30 semblent intéressants
# selon l'importance accordée au rappel.
#
# Le Gradient Boosting sans variables personnelles
# reste un candidat pertinent car ses performances
# sont proches de celles du modèle complet.
#
# DECISION :
# Nous retenons provisoirement les seuils 0,25 et 0,30
# pour poursuivre l'analyse.
#
# Le choix final dépendra des coûts des erreurs
# et des différences de performances entre groupes.
# Les seuils devront idéalement être sélectionnés
# par validation croisée sur l'entraînement.
#
# Le jeu de test reste inutilisé.


# ==========================================
# SELECTION DU SEUIL PAR VALIDATION CROISEE
# ==========================================

import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier

# Modèle initial sans variables personnelles
pipeline_gb_sans = Pipeline([
    ("preprocesseur", creer_preprocesseur(X_train_sans)),
    ("modele", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=1
    ))
])

# Modèle initial avec variables personnelles
pipeline_gb_avec = Pipeline([
    ("preprocesseur", creer_preprocesseur(X_train)),
    ("modele", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=1
    ))
])

# Probabilités obtenues par validation croisée
proba_cv_sans = cross_val_predict(
    pipeline_gb_sans, X_train_sans, y_train,
    cv=cv, method="predict_proba"
)[:, 1]

proba_cv_avec = cross_val_predict(
    pipeline_gb_avec, X_train, y_train,
    cv=cv, method="predict_proba"
)[:, 1]

# ==========================================
# RECHERCHE DU SEUIL
# ==========================================

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

seuils_cv = np.round(np.arange(0.10, 0.51, 0.01), 2)

def choisir_seuil(nom, probabilites):

    resultats = []

    for seuil in seuils_cv:
        pred = (probabilites >= seuil).astype(int)

        resultats.append({
            "Seuil": seuil,
            "Précision": precision_score(y_train, pred, zero_division=0),
            "Rappel": recall_score(y_train, pred, zero_division=0),
            "F1-score": f1_score(y_train, pred, zero_division=0)
        })

    tableau = pd.DataFrame(resultats)

    # Seuil maximisant le F1-score
    meilleur = tableau.loc[tableau["F1-score"].idxmax()]

    print("\n", nom)
    print("Meilleur seuil F1 :", meilleur["Seuil"])
    print("Précision :", round(meilleur["Précision"], 3))
    print("Rappel :", round(meilleur["Rappel"], 3))
    print("F1-score :", round(meilleur["F1-score"], 3))

    # Alternative : rappel d'au moins 60 %
    candidats = tableau[tableau["Rappel"] >= 0.60]

    if not candidats.empty:
        alternative = candidats.sort_values(
            ["Précision", "Seuil"],
            ascending=False
        ).iloc[0]

        print("Seuil avec rappel >= 60 % :",
              alternative["Seuil"])

    return float(meilleur["Seuil"]), tableau


seuil_gb_sans, tableau_seuil_sans = choisir_seuil(
    "GB sans variables personnelles", proba_cv_sans
)

seuil_gb_avec, tableau_seuil_avec = choisir_seuil(
    "GB avec variables personnelles", proba_cv_avec
)


# ==========================================
# VERIFICATION SUR LA VALIDATION
# ==========================================

from sklearn.metrics import confusion_matrix

def evaluer_seuil(nom, probabilites, seuil):

    pred = (probabilites >= seuil).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    return {
        "Modèle": nom,
        "Seuil": seuil,
        "Précision": precision_score(y_val, pred, zero_division=0),
        "Rappel": recall_score(y_val, pred, zero_division=0),
        "F1-score": f1_score(y_val, pred, zero_division=0),
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


resultats_seuil_final = pd.DataFrame([
    evaluer_seuil(
        "GB sans",
        y_proba_gb_sans,
        seuil_gb_sans
    ),
    evaluer_seuil(
        "GB avec",
        y_proba_gb_avec,
        seuil_gb_avec
    )
])

print("\nPERFORMANCES SUR LA VALIDATION")
print(resultats_seuil_final.round(3).to_string(index=False))


# ==========================================
# ANALYSE DES ERREURS SELON LES GROUPES
# ==========================================

# Variables personnelles du jeu de validation
groupes_val = X_val[
    ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
].copy()

# Tranches d'âge
groupes_val["tranche_age"] = pd.cut(
    groupes_val["AGE"],
    bins=[0, 30, 40, 50, 60, float("inf")],
    labels=["21-30", "31-40", "41-50", "51-60", "Plus de 60"]
)

def analyser_groupes(nom, probabilites, seuil):

    donnees = groupes_val.copy()
    donnees["reel"] = y_val.to_numpy()
    donnees["prediction"] = (probabilites >= seuil).astype(int)

    resultats = []

    for variable in ["SEX", "tranche_age", "EDUCATION", "MARRIAGE"]:

        for modalite, groupe in donnees.groupby(
            variable, observed=True
        ):

            tn, fp, fn, tp = confusion_matrix(
                groupe["reel"],
                groupe["prediction"],
                labels=[0, 1]
            ).ravel()

            # Taux calculables uniquement si le groupe
            # contient les observations correspondantes
            fpr = fp / (fp + tn) if fp + tn > 0 else np.nan
            fnr = fn / (fn + tp) if fn + tp > 0 else np.nan

            resultats.append({
                "Modèle": nom,
                "Variable": variable,
                "Groupe": modalite,
                "Effectif": len(groupe),
                "Défauts réels": int(tp + fn),
                "FPR": fpr,
                "FNR": fnr
            })

    return pd.DataFrame(resultats)


erreurs_groupes = pd.concat([
    analyser_groupes(
        "GB sans", y_proba_gb_sans, seuil_gb_sans
    ),
    analyser_groupes(
        "GB avec", y_proba_gb_avec, seuil_gb_avec
    )
], ignore_index=True)

print("\nERREURS SELON LES GROUPES")
print(erreurs_groupes.round(3).to_string(index=False))
