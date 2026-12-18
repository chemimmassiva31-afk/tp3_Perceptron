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

# Apprentissage (A et C en alternance)
while True:
    e = apprentissage(A, cible_A) + apprentissage(C, cible_C)
    if e == 0:
        break

print("A :", propagation(A), " C :", propagation(C))

# Bruit:chaque pixel est inverse avec une probabilite p
def bruiter(x, p):
    x_bruite = x.copy()
    for j in range(20):
        if np.random.rand() < p:
            x_bruite[j] = 1 - x_bruite[j]
    return x_bruite

# Taux de reussite pour un niveau de bruit p
def taux_reussite(p, essais=1000):
    reussites = 0
    for k in range(essais):
        if (propagation(bruiter(A, p)) == cible_A).all():
            reussites += 1
        if (propagation(bruiter(C, p)) == cible_C).all():
            reussites += 1
    return reussites / (2 * essais)

valeurs_p = np.arange(0, 0.55, 0.05)
taux = []
for p in valeurs_p:
    t = taux_reussite(p)
    taux.append(t)
    print("p =", round(p, 2), " taux de reussite =", round(t, 3))

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(A.reshape(5, 4), cmap='gray_r')
ax[0].set_title("A")
ax[1].imshow(bruiter(A, 0.2).reshape(5, 4), cmap='gray_r')
ax[1].set_title("A bruite (p = 0.2)")
ax[2].plot(valeurs_p, taux, marker='o')
ax[2].set_xlabel("probabilite p d'inverser un pixel")
ax[2].set_ylabel("taux de reussite")
ax[2].set_title("Generalisation")
plt.tight_layout()
plt.show()