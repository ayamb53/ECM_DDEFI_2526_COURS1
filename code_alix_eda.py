import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df= pd.read_pickle("services-2024.pkl") 

print("\nShape du dataset :")
print(df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nInfo du dataset :")
df.info()

print("\nAperçu des premières lignes :")
print(df.head())

print("\n=== VARIABLE CIBLE : ARRIVAL DELAY ===")
print(df["Stop:Arrival delay"].describe())

print("\nValeurs manquantes (arrival delay) :")
print(df["Stop:Arrival delay"].isna().mean())

#filtrer pour ne pas garder les lignes dont on ne connait pas le retard (la variable cible)

print("Taille initiale :", df.shape)
df = df.dropna(subset=["Stop:Arrival delay"])
print("Après suppression des retards manquants :", df.shape)

# Les observations sans information sur le retard à l’arrivée sont supprimées car non exploitables pour la prédiction.

# filtrer pour ne pas garder les lignes dont le trajet a été annulé (car le retard associé ne veut rien dire)
df = df[ (~df["Service:Completely cancelled"]) & (~df["Service:Partly cancelled"])]
print("Après suppression des trajets annulés :", df.shape)

print("\nVérification annulations restantes :")
print(df["Service:Completely cancelled"].value_counts())
print(df["Service:Partly cancelled"].value_counts())

# distribution du retard
plt.figure(figsize=(8, 5))
df["Stop:Arrival delay"].clip(-5, 120).hist(bins=100)
plt.title("Distribution du retard à l’arrivée (après nettoyage)")
plt.xlabel("Minutes de retard")
plt.ylabel("Nombre d’observations")
plt.tight_layout()
plt.show()

delay = df["Stop:Arrival delay"]

print("\nRetard moyen :", delay.mean())
print("Retard médian :", delay.median())
print("Proportion trains à l’heure :", (delay <= 0).mean())
print("Proportion retards > 30 min :", (delay > 30).mean())






