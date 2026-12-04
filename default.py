# ================================================================
# PROJET : PREDICTION DU DEFAUT DE PAIEMENT
# ================================================================
# Objectif : prédire le défaut le mois suivant, comparer les modèles, étudier le coût des erreurs et les différences entre groupes.

# ==========================================
# 1. IMPORTATION ET DECOUVERTE DES DONNEES
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,cross_val_predict, RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

donnee_brut = pd.read_excel("default of credit card clients.xlsx", header=1)

print("Aperçu des données :", donnee_brut["PAY_0"])
print("Dimensions :", donnee_brut.shape)
print("\nValeurs manquantes :")
print(donnee_brut.isna().sum())

# Le fichier comporte 30 000 clients, 23 variables explicatives, un identifiant et une cible binaire. 
# Les données brutes ne présentent pas de valeurs manquantes.

# --- 1.1. Contrôles de cohérence ---

variables_bill = [f"BILL_AMT{i}" for i in range(1, 7)]
variables_paiement = [f"PAY_AMT{i}" for i in range(1, 7)]

variables_financieres = (["LIMIT_BAL"] + variables_bill + variables_paiement)

print("Identifiants dupliqués :")
print(donnee_brut["ID"].duplicated().sum())

print("\nLignes identiques :")
print(donnee_brut.duplicated().sum())

print("\nPlafonds nuls ou négatifs :")
print((donnee_brut["LIMIT_BAL"] <= 0).sum())

print("\nRelevés supérieurs au plafond :")

for variable in variables_bill:
    nombre = (
        donnee_brut[variable] > donnee_brut["LIMIT_BAL"]
    ).sum()

    print(variable, ":", nombre)

print("\nPaiements négatifs :")

for variable in variables_paiement:
    nombre = (donnee_brut[variable] < 0).sum()
    print(variable, ":", nombre)

# Aucun identifiant dupliqué, aucune ligne entièrement dupliquée, aucun plafond nul ou négatif et aucun paiement négatif. 
# Des relevés dépassent parfois le plafond (environ 2,66 à 7,05 % selon le mois). Ces dépassements peuvent notamment être liés à des frais, intérêts ou dépassements autorisés.
# Décision : conserver les observations, faute d’erreur certaine.

# --- 1.2. Variables personnelles ---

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

print("\nAGE")
print(donnee_brut["AGE"].describe())

donnee_explo = donnee_brut.copy()

donnee_explo["tranche_age"] = pd.cut(
    donnee_explo["AGE"],
    bins=[0, 30, 40, 50, 60, float("inf")],
    labels=["21-30", "31-40", "41-50", "51-60", "Plus de 60"]
)

resultat_age = donnee_explo.groupby(
    "tranche_age", observed=True
).agg(
    effectif=("ID", "count"),
    taux_defaut=("default payment next month", "mean")
)

resultat_age["taux_defaut"] *= 100

print("\nDéfaut selon l'âge")
print(resultat_age.round(2))


# SEX : Le taux de défaut est de 24,17 % chez les hommes contre 20,78 % chez les femmes.
# MARRIAGE : Les taux varient selon la situation familiale. Attention aux faibles effectifs des codes 0 et 3.
# AGE : Les 31-40 ans ont le taux le plus faible (20,43 %). Le taux augmente ensuite avec les tranches d'âge, mais les plus de 60 ans sont peu nombreux.

# Décision : Conserver ces variables pour l'exploration et l'évaluation des différences entre groupes.
# Leur utilisation dans les modèles reste à décider, en tenant compte des risques de discrimination.

# --- 1.3. Variables financières ---

print("\nSTATISTIQUES DES VARIABLES FINANCIERES")
print(
    donnee_brut[variables_financieres]
    .describe()
    .round(2)
    .T
)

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

# `LIMIT_BAL` est toujours positif.
# `BILL_AMT` peut être nul ou négatif. Ces valeurs peuvent correspondre à des situations financières réelles et ne sont pas forcément des erreurs.
# `PAY_AMT` est souvent nul. Ces valeurs ne sont pas automatiquement des erreurs. 
# VALEURS EXTREMES : Les distributions présentent des montants très élevés. Rien ne justifie de les supprimer uniquement parce qu'ils sont éloignés des autres observations.
# Décision : ne pas supprimer arbitrairement zéros, soldes négatifs ou valeurs extrêmes.

# --- 1.4. Modalités non documentées ---

for variable in ["EDUCATION", "MARRIAGE"]:
    print("\n", variable)
    print(donnee_brut[variable].value_counts().sort_index())

mois = [
    ("PAY_0", "PAY_AMT1", "BILL_AMT2"),
    ("PAY_2", "PAY_AMT2", "BILL_AMT3"),
    ("PAY_3", "PAY_AMT3", "BILL_AMT4"),
    ("PAY_4", "PAY_AMT4", "BILL_AMT5"),
    ("PAY_5", "PAY_AMT5", "BILL_AMT6")
]

for statut, paiement, facture in mois:

    clients = donnee_brut[
        donnee_brut[statut].isin([-2, -1, 0])
        & (donnee_brut[facture] > 0)
    ].copy()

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

# `EDUCATION` contient les codes 0, 5 et 6 (345 clients, 1,15 %) 
# `MARRIAGE` contient le code 0 (54 clients, 0,18 %). 
# Pour les statuts `PAY_x`, comparer les paiements aux relevés précédents lorsque ceux-ci sont positifs :
# `-2` est fréquemment associé à des paiements élevés, 
# `-1` à des remboursements dans les délais (documenté) 
# `0` à de plus faibles paiements relatifs. 
#  Ces observations ne prouvent pas la signification officielle des codes. La décision de recodage est prise plus bas.

# ==========================================
# 2. SEPARATION DES DONNEES
# ==========================================
X = donnee_brut.drop(columns=["ID", "default payment next month"])
y = donnee_brut["default payment next month"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=1
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=1
)

print("Entraînement :", X_train.shape) # (21000, 23) OK
print("Validation :", X_val.shape) # (4500, 23) OK
print("Test :", X_test.shape) # (4500, 23) OK

print("\nProportion de défaut (%) :")
print("Entraînement :", round(y_train.mean() * 100, 2)) # 22.12
print("Validation :", round(y_val.mean() * 100, 2)) # 22.11
print("Test :", round(y_test.mean() * 100, 2)) # 22.13

# Découpage stratifié : 70 % entraînement (21 000), 15 % validation (4 500), 15 % test (4 500). 
# La proportion de défaut reste proche de 22,1 %. Le jeu de test est réservé à la toute dernière évaluation.

# ==========================================
# 3. CREATION DES VARIABLES
# ==========================================
def creer_variables(df):

    df = df.copy()

    pay = ["PAY_0", "PAY_2", "PAY_3",
           "PAY_4", "PAY_5", "PAY_6"]

    df["nb_mois_retard"] = (df[pay] > 0).sum(axis=1)

    df["mois_depuis_retard"] = 6

    for i, variable in enumerate(pay):
        condition = (
            (df["mois_depuis_retard"] == 6)
            & (df[variable] > 0)
        )
        df.loc[condition, "mois_depuis_retard"] = i

    df["nb_retards_consecutifs"] = 0

    retard_continu = pd.Series(True, index=df.index)

    for variable in pay:
        retard_continu = retard_continu & (df[variable] > 0)
        df["nb_retards_consecutifs"] += retard_continu.astype(int)

    solde_recent = df[
        ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]
    ].mean(axis=1)

    solde_ancien = df[
        ["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    ].mean(axis=1)

    df["evolution_solde_moyen"] = solde_recent - solde_ancien

    total_paiements = 0
    total_releves = 0

    for i in range(1, 6):
        paiement = df[f"PAY_AMT{i}"]
        releve = df[f"BILL_AMT{i+1}"]

        total_paiements += paiement.where(releve > 0, 0)
        total_releves += releve.where(releve > 0, 0)

    df["ratio_paiement_global"] = (
        total_paiements / total_releves.where(total_releves > 0)
    )

    df["ratio_solde_plafond"] = (
        df["BILL_AMT1"] / df["LIMIT_BAL"]
    )

    return df

X_train = creer_variables(X_train)
X_val = creer_variables(X_val)
X_test = creer_variables(X_test)

nouvelles_variables = [
    "nb_mois_retard",
    "mois_depuis_retard",
    "nb_retards_consecutifs",
    "evolution_solde_moyen",
    "ratio_paiement_global",
    "ratio_solde_plafond"
]

print(X_train[nouvelles_variables].describe().round(2).T)

print("\nValeurs manquantes :")
print(X_train[nouvelles_variables].isna().sum())

print("\nRatios :")
for variable in ["ratio_paiement_global", "ratio_solde_plafond"]:
    print("\n", variable)
    print(X_train[variable].quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1]))

# Six indicateurs sont d’abord étudiés : fréquence, récence et persistance des retards ; évolution du solde moyen ; ratio de paiement global ; ratio solde/plafond.
# Les transformations sont calculées indépendamment sur chaque ensemble, sans information de la cible.

# --- 3.1. Sélection des variables et nettoyage ---

def recoder_variables(df):
    df = df.copy()

    df["EDUCATION"] = df["EDUCATION"].replace({
        0: 4, 5: 4, 6: 4
    })

    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    pay = ["PAY_0", "PAY_2", "PAY_3",
           "PAY_4", "PAY_5", "PAY_6"]

    df[pay] = df[pay].replace(-2, -1)

    df = df.drop(columns=["ratio_paiement_global"],
                 errors="ignore")

    return df

X_train = recoder_variables(X_train)
X_val = recoder_variables(X_val)
X_test = recoder_variables(X_test)

# --- 3.2. Encodage et standardisation ---

variables_cat = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

variables_num = [
    col for col in X_train.columns
    if col not in variables_cat
]

preprocesseur = ColumnTransformer(
    transformers=[
        ("numerique", StandardScaler(), variables_num),
        ("categorielle", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), variables_cat)
    ]
)

X_train_prep = preprocesseur.fit_transform(X_train)

X_val_prep = preprocesseur.transform(X_val)
X_test_prep = preprocesseur.transform(X_test)

# One-Hot Encoding des catégories et StandardScaler des variables quantitatives. 
# Les paramètres du prétraitement sont appris sur l’entraînement uniquement, puis appliqués à la validation et au test.

# - Cinq nouveaux indicateurs conservés : `nb_mois_retard`, `mois_depuis_retard`, `nb_retards_consecutifs`, `evolution_solde_moyen`, `ratio_solde_plafond`.
# - Ratio exclu : `ratio_paiement_global`. Il est difficile à interpréter et instable.
# - Recodages :
#  `EDUCATION` 0/5/6 → 4 (Autre);  `MARRIAGE` 0 → 3 (Autre)  Les modalités non documentées représentent une très faible proportion 
#   des observations et ne sont pas surreprésentées parmi les clients en défaut de paiement.

#  `PAY_x` −2 → −1, en laissant 0 séparé. Les codes -2 et -1 présentent des comportements de remboursement
#   relativement similaires, contrairement au code 0, associé à des paiements faibles par rapport au relevé précédent.
# - Prudence : les codes `PAY_x` non documentés ne peuvent pas être définis avec certitude sans expertise métier.

#  L’utilité prédictive des cinq variables est examinée plus loin.


# ==========================================
# 4. COMPARAISON DES MODELES INITIAUX
# ==========================================

# Objectif :
# Comparer trois algorithmes en ajoutant progressivement les variables créées puis les variables personnelles.
# La régression logistique est notre modèle de référence. Les paramètres des modèles sont identiques entre configurations.
# Le jeu de test n'est pas utilisé.

# --- 4.1. Définition des groupes de variables ---
variables_perso = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

variables_creees = [
    "nb_mois_retard",
    "mois_depuis_retard",
    "nb_retards_consecutifs",
    "evolution_solde_moyen",
    "ratio_solde_plafond"
]

# --- 4.2. Création des trois configurations ---
configurations = {
    "A - Financières": X_train.drop(
        columns=variables_perso + variables_creees
    ),
    "B - Avec créations": X_train.drop(
        columns=variables_perso
    ),
    "C - Toutes": X_train.copy()
}

# --- 4.3. Définition des trois algorithmes ---
algorithmes = {
    "Régression logistique": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=1, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=1
    )
}

# --- 4.4. Validation croisée stratifiée à trois plis ---
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=1
)

# Prétraitement adapté aux variables présentes
def creer_preprocesseur(X):
    cat = [col for col in variables_cat if col in X.columns]
    num = [col for col in X.columns if col not in cat]

    return ColumnTransformer([
        ("numerique", StandardScaler(), num),
        ("categorielle", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), cat)
    ])

# --- 4.5. Entraînement et comparaison des neuf modèles ---

# Nous avons privilégié la PR-AUC car notre jeu de données est déséquilibré, avec seulement 22 % de défauts.
# Cette métrique évalue le compromis entre la précision et le rappel de la classe qui nous intéresse, 
# contrairement à l'accuracy qui pourrait être élevée même sans détecter aucun défaut.
resultats = []

for nom_algo, modele in algorithmes.items():

    for nom_config, X_config in configurations.items():

        pipeline = Pipeline([
            ("preprocesseur", creer_preprocesseur(X_config)),
            ("modele", clone(modele))
        ])

        scores = cross_validate(
            pipeline,
            X_config,
            y_train,
            cv=cv,
            scoring={
                "PR-AUC": "average_precision",
                "ROC-AUC": "roc_auc"
            },
            return_train_score=True,
            n_jobs=1
        )

        resultats.append({
            "Algorithme": nom_algo,
            "Configuration": nom_config,
            "PR-AUC CV": scores["test_PR-AUC"].mean(),
            "ROC-AUC CV": scores["test_ROC-AUC"].mean(),
            "PR-AUC train": scores["train_PR-AUC"].mean()
        })

# --- 4.6. Tableau des résultats ---
comparaison_initiale = pd.DataFrame(resultats)

print("\nCOMPARAISON DES NEUF MODELES")
print(comparaison_initiale.round(3).to_string(index=False))

# ANALYSE DES NEUF MODELES INITIAUX

# APPORT DES VARIABLES CREEES : Les cinq nouvelles variables améliorent légèrement la PR-AUC des trois algorithmes :
# +0,003 pour la régression logistique,
# +0,001 pour la Random Forest
# et +0,004 pour le Gradient Boosting.
# Nous les conservons provisoirement pour la suite.

# APPORT DES VARIABLES PERSONNELLES : Leur ajout apporte aussi un gain limité :
# +0,003 pour la régression logistique,
# +0,006 pour la Random Forest
# et +0,004 pour le Gradient Boosting.
# Leur intérêt sera mis en balance avec les risques de discrimination.

# COMPARAISON DES ALGORITHMES :
# Le Gradient Boosting obtient les meilleures PR-AUC dans les trois configurations.
# Sa meilleure PR-AUC est de 0,560 avec l'ensemble des variables.

# SURAPPRENTISSAGE :
# La régression logistique présente de faibles écarts entre entraînement et validation croisée.
# La Random Forest présente un surapprentissage très important (PR train proche de 1).
# Le Gradient Boosting présente un écart modéré.

# Conclusion :
# Le Gradient Boosting est actuellement le modèle le plus prometteur, avec ou sans variables personnelles. 
# La Random Forest nécessite une réduction de sa complexité.

# ==========================================
# 5. OPTIMISATION DES MODELES SELECTIONNES
# ==========================================

# Objectif :
# Optimiser les quatre modèles les plus prometteurs.
# La PR-AUC est notre critère principal.
# Le prétraitement est réalisé dans chaque pli de CV.
# Le jeu de test n'est jamais utilisé.

#  --- 5.1 Définir les paramètres à tester ---
parametres_log = {
    "modele__C": [0.01, 0.1, 0.5, 1, 5, 10]
}

parametres_rf = {
    "modele__max_depth": [4, 6, 8, 12, 16],
    "modele__min_samples_leaf": [5, 10, 20, 40],
    "modele__max_features": ["sqrt", 0.5]
}

parametres_gb = {
    "modele__n_estimators": [100, 150, 200, 300],
    "modele__learning_rate": [0.03, 0.05, 0.1],
    "modele__max_depth": [2, 3],
    "modele__min_samples_leaf": [10, 20, 40],
    "modele__subsample": [0.8, 1.0]
}

#  --- 5.2. Modèles et configurations sélectionnés ---
candidats = {
    "Régression logistique B": (
        LogisticRegression(max_iter=2000),
        configurations["B - Avec créations"],
        parametres_log,
        6
    ),
    "Random Forest C": (
        RandomForestClassifier(
            n_estimators=200, random_state=1, n_jobs=1
        ),
        configurations["C - Toutes"],
        parametres_rf,
        12
    ),
    "Gradient Boosting B": (
        GradientBoostingClassifier(random_state=1),
        configurations["B - Avec créations"],
        parametres_gb,
        12
    ),
    "Gradient Boosting C": (
        GradientBoostingClassifier(random_state=1),
        configurations["C - Toutes"],
        parametres_gb,
        12
    )
}

#  --- 5.3. Optimisation des quatre candidats ---
modeles_optimises = {}
resultats_optimisation = []

for nom, (modele, X_config, parametres, iterations) in candidats.items():

    pipeline = Pipeline([
        ("preprocesseur", creer_preprocesseur(X_config)),
        ("modele", modele)
    ])

    recherche = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parametres,
        n_iter=iterations,
        scoring="average_precision",
        cv=cv,
        random_state=1,
        n_jobs=-1,
        refit=True
    )

    recherche.fit(X_config, y_train)

    # Conserver le modèle optimisé
    modeles_optimises[nom] = recherche.best_estimator_

    resultats_optimisation.append({
        "Modèle": nom,
        "PR-AUC CV optimisée": recherche.best_score_,
        "Paramètres": recherche.best_params_
    })

#  --- 5.4. Affichage des résultats ---
comparaison_optimisation = pd.DataFrame(resultats_optimisation)

print("\nRESULTATS DE L'OPTIMISATION")
print(
    comparaison_optimisation[
        ["Modèle", "PR-AUC CV optimisée"]
    ].round(3).to_string(index=False)
)

print("\nMEILLEURS PARAMETRES")
for _, ligne in comparaison_optimisation.iterrows():
    print("\n", ligne["Modèle"])
    print(ligne["Paramètres"])


# La régression logistique reste stable (PR-AUC = 0,542).

# La Random Forest progresse nettement : sa PR-AUC passe de 0,536 à 0,560.
# La limitation de la complexité des arbres semble bénéfique, mais le surapprentissage reste à vérifier.
#
# Le Gradient Boosting progresse légèrement :
# - Sans variables personnelles : 0,556 à 0,561.
# - Avec variables personnelles : 0,560 à 0,563.
#
# Le Gradient Boosting avec toutes les variables obtient la meilleure PR-AUC en validation croisée.
# Cependant, son avantage sur la version sans variables personnelles est très faible.
#
# Décision :
# Conserver les quatre candidats pour vérifier leurs performances et leur généralisation sur le jeu de validation.


# ==========================================
# 6. EVALUATION DES MODELES OPTIMISES
# ==========================================

# Objectif :
# Vérifier les performances des quatre modèles sur le jeu de validation et leur surapprentissage.

# Préparer les trois configurations sur la validation
configurations_val = {
    "B": X_val.drop(columns=variables_perso),
    "C": X_val
}

resultats_validation = []

for nom, modele in modeles_optimises.items():

    # Choisir les données correspondant au modèle
    configuration = nom[-1]
    X_tr = configurations["B - Avec créations"] if configuration == "B" else configurations["C - Toutes"]
    X_v = configurations_val[configuration]

    # Probabilités prédites
    proba_train = modele.predict_proba(X_tr)[:, 1]
    proba_val = modele.predict_proba(X_v)[:, 1]

    # Calcul des performances
    pr_train = average_precision_score(y_train, proba_train)
    pr_val = average_precision_score(y_val, proba_val)

    resultats_validation.append({
        "Modèle": nom,
        "PR-AUC train": pr_train,
        "PR-AUC validation": pr_val,
        "Écart train-val": pr_train - pr_val,
        "ROC-AUC validation": roc_auc_score(y_val, proba_val)
    })

comparaison_validation = pd.DataFrame(resultats_validation)

print("\nPERFORMANCES DES MODELES OPTIMISES")
print(comparaison_validation.round(3).to_string(index=False))

# REGRESSION LOGISTIQUE B :
# PR-AUC validation = 0,536.
# Très faible écart train-validation (0,014). Modèle stable, conservé comme référence.

# RANDOM FOREST C :
# PR-AUC validation = 0,549.
# L'optimisation améliore les performances et réduit fortement le surapprentissage. Un écart de 0,112 persiste néanmoins.

# GRADIENT BOOSTING :
# B : PR-AUC = 0,549, écart = 0,056.
# C : PR-AUC = 0,553, écart = 0,064.
# Les deux modèles généralisent relativement bien.
# L'apport des variables personnelles reste limité.

# COMPARAISON AVANT / APRES :
# La Random Forest progresse en validation.
# Les Gradient Boosting optimisés ne dépassent pas leurs versions initiales sur la validation.

# Décision :
# Conserver la régression logistique comme référence,
# la Random Forest optimisée et les deux versions initiales et optimisées du Gradient Boosting.
# Le choix final dépendra aussi du coût des erreurs.

# ==========================================
# 7. CHOIX DU SEUIL SELON LE COUT DES ERREURS
# ==========================================

# Objectif :
# Comparer les modèles en considérant qu'un défaut non détecté coûte plus cher qu'une fausse alerte.
# Les seuils sont choisis sur l'entraînement par validation croisée. 
# Le test reste inutilisé.

# --- 7.1. Regrouper les modèles candidats
candidats_seuil = {
    "Logistique B optimisée": (
        modeles_optimises["Régression logistique B"],
        configurations["B - Avec créations"]
    ),
    "RF C optimisée": (
        modeles_optimises["Random Forest C"],
        configurations["C - Toutes"]
    ),
    "GB B initial": (
        Pipeline([
            ("preprocesseur", creer_preprocesseur(
                configurations["B - Avec créations"]
            )),
            ("modele", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=1
            ))
        ]),
        configurations["B - Avec créations"]
    ),
    "GB B optimisé": (
        modeles_optimises["Gradient Boosting B"],
        configurations["B - Avec créations"]
    ),
    "GB C initial": (
        Pipeline([
            ("preprocesseur", creer_preprocesseur(
                configurations["C - Toutes"]
            )),
            ("modele", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=1
            ))
        ]),
        configurations["C - Toutes"]
    ),
    "GB C optimisé": (
        modeles_optimises["Gradient Boosting C"],
        configurations["C - Toutes"]
    )
}

# --- 7.2. Scénarios de coûts et seuils à comparer ---
couts_fn = [2, 5, 10]
seuils = np.round(np.arange(0.01, 0.81, 0.01), 2)

resultats_couts = []

# --- 7.3. Calculer les probabilités en validation croisée ---
for nom, (modele, X_config) in candidats_seuil.items():

    probabilites = cross_val_predict(
        clone(modele),
        X_config,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    # --- 7.4. Chercher le meilleur seuil pour chaque coût
    for cout_fn in couts_fn:

        meilleur_cout = float("inf")
        meilleur_resultat = None

        for seuil in seuils:

            predictions = (probabilites >= seuil).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_train, predictions, labels=[0, 1]
            ).ravel()

            cout_total = fp + cout_fn * fn

            if cout_total < meilleur_cout:
                meilleur_cout = cout_total

                meilleur_resultat = {
                    "Modèle": nom,
                    "Coût FN": cout_fn,
                    "Seuil": seuil,
                    "FP": fp,
                    "FN": fn,
                    "Rappel": tp / (tp + fn),
                    "Précision": tp / (tp + fp) if tp + fp else 0,
                    "Coût total": cout_total
                }

        resultats_couts.append(meilleur_resultat)

# --- 7.5. Tableau comparatif ---
comparaison_couts = pd.DataFrame(resultats_couts)

print("\nCOMPARAISON DES COUTS ET DES SEUILS")
print(
    comparaison_couts
    .sort_values(["Coût FN", "Coût total"])
    .round(3)
    .to_string(index=False)
)

# --- 7.6. Meilleur candidat pour chaque scénario ---
meilleurs_couts = comparaison_couts.loc[
    comparaison_couts.groupby("Coût FN")["Coût total"].idxmin()
]

print("\nMEILLEUR MODELE PAR SCENARIO")
print(
    meilleurs_couts
    .sort_values("Coût FN")
    .round(3)
    .to_string(index=False)
)


# Nous comparons trois scénarios dans lesquels un défaut non détecté coûte 2, 5 ou 10 fois plus cher qu'une fausse alerte.
# Le Gradient Boosting C optimisé obtient le coût le plus faible dans les trois scénarios.
# Lorsque le coût d'un défaut manqué augmente, le seuil diminue et le rappel augmente. Cela entraîne aussi davantage de faux positifs.
# Les variables personnelles n'apportent qu'une faible réduction du coût total.

# Décision :
# Conserver provisoirement les Gradient Boosting B et C pour la dernière comparaison.
# Les coûts utilisés sont hypothétiques.


# ==========================================
# 8. VERIFICATION DES SEUILS SUR LA VALIDATION
# ==========================================

# Objectif :
# Vérifier les seuils choisis par validation croisée sur les 4 500 clients du jeu de validation.
# Aucun nouveau seuil n'est recherché.

# --- 8.1. Résultats de validation pour les coûts ---

resultats_validation_couts = []


for nom, (modele, X_config) in candidats_seuil.items():

    # Ajuster les deux modèles initiaux non encore entraînés
    # (les modèles optimisés sont déjà entraînés).
    if "initial" in nom:
        modele.fit(X_config, y_train)

    # Choisir la configuration correspondante en validation
    if " B " in nom:
        X_v = X_val.drop(columns=variables_perso)
    else:
        X_v = X_val

    # Probabilités sur le jeu de validation
    probabilites = modele.predict_proba(X_v)[:, 1]

    # Reprendre les trois seuils choisis précédemment
    lignes_modele = comparaison_couts[
        comparaison_couts["Modèle"] == nom
    ]

    for _, ligne in lignes_modele.iterrows():

        cout_fn = int(ligne["Coût FN"])
        seuil = ligne["Seuil"]

        predictions = (probabilites >= seuil).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        cout_total = fp + cout_fn * fn

        resultats_validation_couts.append({
            "Modèle": nom,
            "Coût FN": cout_fn,
            "Seuil": seuil,
            "FP": fp,
            "FN": fn,
            "Rappel": tp / (tp + fn),
            "Précision": tp / (tp + fp) if tp + fp else 0,
            "Coût / 1000": cout_total / len(y_val) * 1000
        })

# --- 8.2. Tableau comparatif ---
validation_couts = pd.DataFrame(resultats_validation_couts)

print("\nVERIFICATION DES COUTS SUR LA VALIDATION")
print(
    validation_couts
    .sort_values(["Coût FN", "Coût / 1000"])
    .round(3)
    .to_string(index=False)
)



# Les seuils ont été sélectionnés par validation croisée, puis évalués sur les 4500 clientsdu jeu de validation.
 
# COUT FN = 2 :
# Le GB C initial obtient le coût le plus faible (298,0 unités pour 1000 clients).
# Les performances des meilleurs modèles sont cependant très proches.

# COUT FN = 5 :
# La RF C optimisée obtient le coût minimal (557,8 unités pour 1000 clients).
# Le GB C optimisé est presque équivalent.

# COUT FN = 10 :
# Le GB C optimisé obtient le coût minimal (691,1 unités pour 1000 clients).
# Le rappel atteint 92,9 %, mais le nombre de fausses alertes devient très important.

# VARIABLES PERSONNELLES :
# Le GB avec variables personnelles obtient des coûts légèrement inférieurs au GB sans.
# Leur apport doit toutefois être comparé aux risques de discrimination.

# Conclusion :
# Aucun modèle n'est nettement supérieur dans tous les scénarios.
# Le choix dépend du coût des erreurs.
# L'analyse des erreurs selon les groupes reste nécessaire avant de figer le modèle.
# ==========================================
# 9. ANALYSE DES ERREURS SELON LES GROUPES
# ==========================================

# Objectif :
# Comparer les erreurs des trois modèles candidats selon le sexe, l'âge, les études et la situation familiale.
# On utilise le scénario où un FN coûte 5 fois un FP.
# Les variables personnelles servent aussi à l'audit du modèle B, même s'il ne les utilise pas pour prédire.
# Le jeu de test reste inutilisé.

# --- 9.1. Préparer les groupes à étudier ---
groupes = X_val[
    ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
].copy()

groupes["Tranche âge"] = pd.cut(
    groupes["AGE"],
    bins=[0, 30, 40, 50, 60, float("inf")],
    labels=["21-30", "31-40", "41-50", "51-60", "Plus de 60"]
)

groupes["Défaut réel"] = y_val.to_numpy()

# --- 9.2. Choisir les trois candidats ---
modeles_audites = [
    "GB B optimisé",
    "GB C optimisé",
    "RF C optimisée"
]

resultats_groupes = []

# --- 9.3. Évaluer les erreurs de chaque modèle ---
for nom in modeles_audites:

    modele = candidats_seuil[nom][0]

    # Sélectionner les bonnes variables explicatives
    if nom == "GB B optimisé":
        X_v = X_val.drop(columns=variables_perso)
    else:
        X_v = X_val

    # Récupérer le seuil choisi pour le scénario FN × 5
    seuil = comparaison_couts.loc[
        (comparaison_couts["Modèle"] == nom)
        & (comparaison_couts["Coût FN"] == 5),
        "Seuil"
    ].iloc[0]

    # Prédictions sur la validation
    proba = modele.predict_proba(X_v)[:, 1]
    donnees = groupes.copy()
    donnees["Prédiction"] = (proba >= seuil).astype(int)

    # Calcul des erreurs pour chaque groupe
    for variable in ["SEX", "Tranche âge", "EDUCATION", "MARRIAGE"]:

        for modalite, groupe in donnees.groupby(
            variable, observed=True
        ):

            tn, fp, fn, tp = confusion_matrix(
                groupe["Défaut réel"],
                groupe["Prédiction"],
                labels=[0, 1]
            ).ravel()

            # Taux de faux positifs et faux négatifs
            fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan

            resultats_groupes.append({
                "Modèle": nom,
                "Variable": variable,
                "Groupe": modalite,
                "Effectif": len(groupe),
                "Non-défauts": tn + fp,
                "Défauts": fn + tp,
                "FPR": fpr,
                "FNR": fnr
            })

# --- 9.4. Afficher les résultats ---
analyse_groupes = pd.DataFrame(resultats_groupes)

print("\nERREURS SELON LES GROUPES - SCENARIO FN x 5")
print(
    analyse_groupes
    .round(3)
    .to_string(index=False)
)


# Objectif :
# Vérifier si les erreurs diffèrent selon le sexe, l'âge, le niveau d'études et la situation familiale.
# Scénario étudié : coût FN = 5 et coût FP = 1.

# SEXE :
# Le GB B présente les écarts les plus faibles entre hommes et femmes parmi les trois modèles :
# 6,3 points de FPR et 2,7 points de FNR.
# Le GB C présente des écarts plus importants (9,7 points de FPR et 5,9 points de FNR).

# AUTRES VARIABLES :
# Des différences existent également selon l'âge,les études et la situation familiale.
# Certains groupes ont cependant de très faibles effectifs, ce qui rend leurs taux peu fiables.

# COMPARAISON DES GB :
# Le GB B détecte davantage de défauts (79,8 % de rappel contre 77,6 % pour le GB C).
# Il génère toutefois davantage de fausses alertes.
# Le GB C présente un coût global légèrement inférieur dans le scénario FN x 5.
# Le GB B n'utilise pas directement les variables personnelles et présente ici des écarts entre sexes moins importants.

# Conclusion :
# Les variables personnelles apportent un gain économique limité dans ce scénario hypothétique.
# Leur suppression ne garantit pas l'absence de biais.
# Les GB B et C restent des candidats pertinents.
# Le modèle final n'est pas encore sélectionné.
# Le jeu de test reste inutilisé.


# ==========================================
# 10. IMPORTANCE DES VARIABLES
# ==========================================

# Objectif :
# Identifier les variables les plus importantes pour les Gradient Boosting B et C optimisés.
# Nous utilisons la PR-AUC sur la validation.
# Le jeu de test reste inutilisé.

# --- 10.1. Les deux modèles retenus pour l'interprétation --- 
modeles_importance = {
    "GB B optimisé": (
        modeles_optimises["Gradient Boosting B"],
        X_val.drop(columns=variables_perso)
    ),
    "GB C optimisé": (
        modeles_optimises["Gradient Boosting C"],
        X_val
    )
}

# --- 10.2. Calcul de l'importance des variables ---
importances = {}

for nom, (modele, X_v) in modeles_importance.items():

    resultat = permutation_importance(
        modele,
        X_v,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=1,
        n_jobs=1
    )

    tableau = pd.DataFrame({
        "Variable": X_v.columns,
        "Importance": resultat.importances_mean,
        "Ecart-type": resultat.importances_std
    })

    tableau = tableau.sort_values(
        "Importance", ascending=False
    )

    importances[nom] = tableau

    # Les 10 variables les plus importantes
    print("\n", nom)
    print("TOP 10 DES VARIABLES")
    print(tableau.head(10).round(4).to_string(index=False))

# --- 10.3. Importance de nos cinq variables créées ---
print("\nIMPORTANCE DES CINQ VARIABLES CREEES")

for nom, tableau in importances.items():

    print("\n", nom)
    print(
        tableau[
            tableau["Variable"].isin(variables_creees)
        ].round(4).to_string(index=False)
    )


# --- Interprétation de l'importance des variables ---

# La variable mois_depuis_retard est de loin la plus importante pour les deux Gradient Boosting.
# Sa permutation diminue la PR-AUC d'environ 0,167.
# PAY_0 et nb_mois_retard arrivent ensuite.
# Les informations liées aux retards de paiement jouent donc un rôle central dans les prédictions.
# Les cinq variables créées présentent une importance positive, mais inégale. nb_retards_consecutifs contribue peu individuellement.
# Les deux modèles utilisent globalement les mêmes informations financières.
# Aucune variable personnelle n'apparaît parmi les dix premières du modèle C.

# Conclusion :
# La récence et la fréquence des retards constituent les principaux signaux prédictifs.
# Les variables créées apportent de l'information et sont conservées pour la suite.
# L'importance par permutation ne permet pas de conclure à une relation causale ni au sens de l'effet de chaque variable sur le risque.

# ==========================================
# 11. SELECTION DU MODELE FINAL
# ==========================================

# Le GB B optimisé est retenu : PR-AUC de 0,549 sur la validation, proche du GB C (0,553), sans utiliser les variables personnelles.
# Avec FN = 5 x FP, le seuil CV de 0,14 détecte 79,8 % des défauts en validation. Son coût est un peu supérieur à celui du GB C
# (571,3 contre 558,7 unités / 1000), compromis accepté pour limiter les données personnelles et certains écarts entre groupes.
# Ces coûts sont hypothétiques et l'absence de variables personnelles ne garantit pas l'absence de discrimination.
# Modèle et seuil fixés AVANT l'évaluation sur le test.

modele_final = modeles_optimises["Gradient Boosting B"]
seuil_final = 0.14
cout_fn = 5


# ==========================================
# 12. EVALUATION FINALE SUR LE TEST
# ==========================================

# Une seule évaluation sur les 4500 clients jamais utilisés pour choisir le modèle. Le prétraitement est déjà inclus dans le Pipeline.
X_test_final = X_test.drop(columns=variables_perso)
proba_test = modele_final.predict_proba(X_test_final)[:, 1]
pred_test = (proba_test >= seuil_final).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
resultats_test = pd.DataFrame([{
    "Accuracy": accuracy_score(y_test, pred_test),
    "Précision": precision_score(y_test, pred_test),
    "Rappel": recall_score(y_test, pred_test),
    "F1-score": f1_score(y_test, pred_test),
    "ROC-AUC": roc_auc_score(y_test, proba_test),
    "PR-AUC": average_precision_score(y_test, proba_test),
    "TN": tn, "FP": fp, "FN": fn, "TP": tp
}])

cout_total = fp + cout_fn * fn
cout_1000 = cout_total / len(y_test) * 1000

print("\nPERFORMANCES FINALES SUR LE TEST")
print(resultats_test.round(3).to_string(index=False))
print("\nMATRICE DE CONFUSION")
print(confusion_matrix(y_test, pred_test))
print("\nCOUT DES ERREURS")
print("Coût total :", cout_total)
print("Coût pour 1000 clients :", round(cout_1000, 2))

# Résultats : rappel 78,9 %, précision 34,1 %, PR-AUC 0,560.
# Le modèle détecte 786 défauts, en manque 210 et crée 1520 alertes injustifiées. 
# Coût : 571,11 unités / 1000 (571,33 en validation).
# Les résultats sont proches de la validation, mais le seuil bas entraîne de nombreuses fausses alertes.

# ==========================================
# 13. EXPLICATION DE TROIS CLIENTS AVEC SHAP
# ==========================================

# Un vrai positif, un faux positif et un faux négatif illustrent les réussites et les limites du modèle sans modifier ses paramètres.
y_reel = np.asarray(y_test)
y_predit = np.asarray(pred_test)
situations = {
    "Vrai positif": np.where((y_reel == 1) & (y_predit == 1))[0][0],
    "Faux positif": np.where((y_reel == 0) & (y_predit == 1))[0][0],
    "Faux négatif": np.where((y_reel == 1) & (y_predit == 0))[0][0]
}

preprocesseur_final = modele_final[:-1]
gb_final = modele_final.steps[-1][1]
X_test_transforme = preprocesseur_final.transform(X_test_final)
noms_variables = [
    nom.split("__", 1)[-1]
    for nom in preprocesseur_final.get_feature_names_out()
]
explainer = shap.TreeExplainer(gb_final)

variables_a_afficher = [
    "PAY_0", "mois_depuis_retard", "nb_mois_retard",
    "nb_retards_consecutifs", "ratio_solde_plafond",
    "evolution_solde_moyen", "LIMIT_BAL"
]

for situation, i in situations.items():
    # Conserver les noms des variables dans le graphique SHAP.
    client = pd.DataFrame(
        X_test_transforme[i:i + 1], columns=noms_variables
    )
    explication = explainer(client)[0]
    contributions = pd.DataFrame({
        "Variable": noms_variables,
        "Contribution SHAP": explication.values
    })
    contributions = contributions.reindex(
        contributions["Contribution SHAP"].abs().sort_values(
            ascending=False
        ).index
    )

    print("\nSITUATION :", situation, "- Position :", i)
    print("Défaut réel :", y_reel[i], "| Prédiction :", y_predit[i])
    print("Probabilité estimée :", round(proba_test[i], 3))
    print("\nVALEURS REELLES DU CLIENT")
    print(X_test_final.iloc[i][variables_a_afficher].to_string())
    print("\nVARIABLES LES PLUS INFLUENTES")
    print(contributions.head(8).round(4).to_string(index=False))

    shap.plots.waterfall(explication, max_display=10, show=False)
    plt.title(situation)
    plt.tight_layout()
    plt.show()

# Les contributions SHAP décrivent le score du modèle (log-odds), pas les causes du défaut ni des points de probabilité.
# Vrai positif (72,3 %) : retards récents et PAY_0=2 augmentent le score.
# Faux positif (32,7 %) : alerte déclenchée malgré l'absence de défaut.
# Faux négatif (11,3 %) : les indicateurs financiers abaissent le score sous le seuil de 14 %, malgré un défaut réel.


# ==========================================
# 14. CONCLUSION GENERALE
# ==========================================

# 1. Les retards récents et fréquents sont les signaux les plus utiles.
# 2. Le Gradient Boosting surpasse légèrement la régression logistique la version B évite l'usage direct des variables personnelles.
# 3. Le seuil 0,14 (FN = 5 x FP) détecte 78,9 % des défauts du test, mais génère 1520 fausses alertes pour 4500 clients.
# 4. Les erreurs varient selon les groupes : retirer les variables personnelles ne suffit pas à démontrer l'équité du modèle.
# Limites : coûts hypothétiques,  nombreuses fausses alertes. 
# le modèle ne doit pas décider seul pour la banque.