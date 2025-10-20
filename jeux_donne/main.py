import numpy as np
import faker
from faker import Faker
import matplotlib.pyplot as plt

def generer_donnees(n=200, seed=42):
    fake = Faker()
    np.random.seed(seed)

    names = [fake.name() for _ in range(n)]
    cities = [fake.city() for _ in range(n)]
    age = np.random.randint(18, 70, size=n)
    experience = np.maximum(0, age - np.random.randint(16, 25, size=n))
    hours_per_week = np.random.normal(40, 6, size=n).clip(10, 80)
    education_level = np.random.choice([1, 2, 3, 4], size=n, p=[0.25, 0.45, 0.25, 0.05])
    noise = np.random.normal(0, 10, size=n)
    score = 0.5 * age + 1.8 * experience + 2.5 * education_level + 0.1 * hours_per_week + noise

    X = np.column_stack((age, experience, hours_per_week, education_level))
    y = score

    return X,y, names, cities

def entrainer_model(X, y):
    x_biais = np.column_stack((np.ones(X.shape[0]), X))

    beta = np.linalg.inv(x_biais.T @ x_biais) @ x_biais.T @ y
    
    print("\n=== COEFFICIENTS DU MODÈLE ===")
    print(f"β0 (biais)           = {beta[0]:.4f}")
    print(f"β1 (âge)             = {beta[1]:.4f}")
    print(f"β2 (expérience)      = {beta[2]:.4f}")
    print(f"β3 (heures/semaine)  = {beta[3]:.4f}")
    print(f"β4 (éducation)       = {beta[4]:.4f}")
    
    return beta

def predire(X, coefficients):
    x_biais = np.column_stack((np.ones(X.shape[0]), X))
    y_pred = x_biais @ coefficients
    return y_pred

def verifier_residus(y, y_pred):
    residus = y - y_pred
    somme_residus = np.sum(residus)
    print(f"\nSomme des residus : {somme_residus:.6f}")
    return residus

def afficher_graphique(y, y_pred):
    plt.figure(figsize=(8,5))
    plt.scatter(y, y_pred, alpha=0.6)
    plt.plot([min(y), max(y)], [min(y), max(y)], color='red', linestyle='--')
    plt.xlabel("Score reel")
    plt.ylabel("Score predit")
    plt.title("Regression lineaire : Score reel vs score predit")
    plt.grid(True)
    plt.show()

def detecter_points_aberrants(y, y_pred, seuil = 2.0):
    residus = y - y_pred
    std_residus = np.std(residus)
    outliers = np.where(np.abs(residus) > seuil * std_residus)[0]
    print(f"\nNombre de points aberrants detectes : {len(outliers)}")
    return outliers

def recalculer_sans_aberrants(X, y, beta_initial, seuil=2.0):
    y_pred = predire(X, beta_initial)

    residus = y - y_pred
    std_residus = np.std(residus)
    outliers = np.where(np.abs(residus) > seuil * std_residus)[0]

    print(f"\n Nombre de points aberrants a supprimer : {len(outliers)}")


    x_clean = np.delete(X, outliers, axis=0)
    y_clean = np.delete(y, outliers, axis=0)

    beta_new = entrainer_model(x_clean, y_clean)

    return x_clean, y_clean, beta_new

def main():
    print("=== VALIDATION DU MODELE AVEC GESTION DES POINTS ABERRANTS ===")

    # Génération des données
    X, y, names, cities = generer_donnees()
    print(f"Jeu de données généré : {X.shape[0]} individus")

    # Entraînement initial
    beta_initial = entrainer_model(X, y)

    # Prédiction initiale
    y_pred = predire(X, beta_initial)
    print("\n Prédictions calculées")

    # Vérification des résidus
    residus = verifier_residus(y, y_pred)

    # Graphique initial
    afficher_graphique(y, y_pred)

    # Détection et suppression des points aberrants, puis réentraînement
    X_clean, y_clean, beta_new = recalculer_sans_aberrants(X, y, beta_initial)

    # Prédiction sur jeu nettoyé
    y_pred_clean = predire(X_clean, beta_new)

    # Vérification des résidus après nettoyage
    verifier_residus(y_clean, y_pred_clean)

    # Graphique après nettoyage
    afficher_graphique(y_clean, y_pred_clean)

    print("\n Comparaison des coefficients :")
    print("Coefficients initiaux :", np.round(beta_initial, 3))
    print("Coefficients nettoyés :", np.round(beta_new, 3))

if __name__ == "__main__":
    main()