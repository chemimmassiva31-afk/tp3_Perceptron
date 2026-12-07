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

print("Avant apprentissage")
print("A :", propagation(A))
print("C :", propagation(C))

iteration = 0
while True:
    e = apprentissage(A, cible_A) + apprentissage(C, cible_C)
    iteration += 1
    if e == 0 or iteration > 200:
        break

print("Apres apprentissage (", iteration, "iterations )")
print("A :", propagation(A))
print("C :", propagation(C))
print("W :")
print(np.round(W, 2))