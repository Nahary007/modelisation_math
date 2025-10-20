import numpy as np
import faker
from faker import Faker

fake = Faker()
np.random.seed(42)

#nombre d'echantillon
n_echantillon = 200

#generation des donnees factices
names = [fake.name() for _ in range(n_echantillon)]
cities = [fake.city() for _ in range(n_echantillon)]


#variables numeriques
age = np.random.randint(18, 70, size=n_echantillon)
experience = np.maximum(0, age - np.random.randint(16, 25, size=n_echantillon))
hours_per_week = np.random.normal(40, 6, size=n_echantillon).clip(10, 80)
education_level = np.random.choice([1, 2, 3, 4], size=n_echantillon, p=[0.25, 0.45, 0.25, 0.05])

noise = np.random.normal(0, 10, size=n_echantillon)
score = 0.5 * age + 1.8 * experience + 2.5 * education_level + 0.1 * hours_per_week + noise

print("APPERCU DU JEU DE DONNEE")
for i in range(10):
    print(f"{i+1:03d} | {names[i]:20s}| {cities[i]:15s} |"
          f"Age : {age[i]:2d} | Exp: {experience[i]:2d} |"
          f"Heures : {hours_per_week[i]:5.1f} | Edu : {education_level[i]} |"
          f"Score : {score[i]:6.2f}")
    
print("\n=== STATISTIQUES ===")
print("Nombre d'echantillons : ", n_echantillon)
print("Age moyen : ", np.mean(age))
print("Score moyen : ", np.mean(score))
print("Age min / max : ", np.min(age), "/", np.max(age))
print("Score min / max :", np.min(score), "/", np.max(score))
print("\nJeu de données generer avec succes.")