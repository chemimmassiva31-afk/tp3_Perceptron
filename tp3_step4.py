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

def propagation(x):
    s = W @ x - theta
    return (s >= 0) * 1

def apprentissage(x, yt):
    y = propagation(x)
    erreur = yt - y
    for i in range(2):
        for j in range(20):
            W[i, j] = W[i, j] + mu * erreur[i] * x[j]
    return int(np.abs(erreur).sum())

# Apprentissage et affichage de l'erreur de A et de C a chaque iteration
err_A = []
err_C = []
iter = 0
while True:
    eA = apprentissage(A, cible_A)
    eC = apprentissage(C, cible_C)
    err_A.append(eA)
    err_C.append(eC)
    iter += 1
    if eA + eC == 0 or iter > 200:
        break

print("Iterations :", iter)
print("A :", propagation(A))
print("C :", propagation(C))
plt.plot(err_A, marker='o', label='erreur pour A')
plt.plot(err_C, marker='s', label='erreur pour C')
plt.xlabel("iteration")
plt.ylabel("erreur")
plt.title("Erreur pendant l'apprentissage")
plt.legend()
plt.show()