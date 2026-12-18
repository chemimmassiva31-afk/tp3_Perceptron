import numpy as np
import matplotlib.pyplot as plt

A = np.array([0,1,1,0,
              1,0,0,1,
              1,1,1,1,
              1,0,0,1,
              1,0,0,1])

C = np.array([0,1,1,1,
              1,0,0,0,
              1,0,0,0,
              1,0,0,0,
              0,1,1,1])

cible_A = np.array([1, 0])
cible_C = np.array([0, 1])

theta = 1
mu = 0.1
W = np.zeros((2, 20))

# Equation 1
def propagation(x):
    s = W @ x - theta
    return (s >= 0) * 1

# Equation 2
def apprentissage(x, yt):
    y = propagation(x)
    erreur = yt - y
    for i in range(2):
        for j in range(20):
            W[i, j] = W[i, j] + mu * erreur[i] * x[j]
    return int(np.abs(erreur).sum())

# Erreur du reseau sur A et sur C
def erreur_totale():
    eA = int(np.abs(cible_A - propagation(A)).sum())
    eC = int(np.abs(cible_C - propagation(C)).sum())
    return eA + eC

# Methode 1:A jusqu'a ce que ce soit correct, puis C jusqu'a ce que ce soit correct
def methode_1():
    erreurs = []
    while True:
        while apprentissage(A, cible_A) != 0:
            erreurs.append(erreur_totale())
        while apprentissage(C, cible_C) != 0:
            erreurs.append(erreur_totale())
        erreurs.append(erreur_totale())
        if erreur_totale() == 0:
            break
    return erreurs

# Methode2:A et C en alternance
def methode_2():
    erreurs = []
    while True:
        apprentissage(A, cible_A)
        erreurs.append(erreur_totale())
        apprentissage(C, cible_C)
        erreurs.append(erreur_totale())
        if erreur_totale() == 0:
            break
    return erreurs

W = np.zeros((2, 20))
erreurs_1 = methode_1()
print("Methode 1 :", len(erreurs_1), "presentations")
print("A :", propagation(A), " C :", propagation(C))

W = np.zeros((2, 20))
erreurs_2 = methode_2()
print("Methode 2 :", len(erreurs_2), "presentations")
print("A :", propagation(A), " C :", propagation(C))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(erreurs_1, marker='o')
ax[0].set_title("Methode 1 : A puis C")
ax[0].set_xlabel("presentation")
ax[0].set_ylabel("erreur totale")
ax[1].plot(erreurs_2, marker='o')
ax[1].set_title("Methode 2 : A et C alternes")
ax[1].set_xlabel("presentation")
ax[1].set_ylabel("erreur totale")
plt.tight_layout()
plt.show()