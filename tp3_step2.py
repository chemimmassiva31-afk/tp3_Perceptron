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

theta = 1         
W = np.zeros((2, 20))  

# Equation1
def propagation(x):
    s = W @ x - theta
    return (s >= 0) * 1 

print("A :", propagation(A))
print("C :", propagation(C))

fig, ax = plt.subplots(1, 2)
ax[0].imshow(A.reshape(5, 4), cmap='gray_r'); ax[0].set_title('A')
ax[1].imshow(C.reshape(5, 4), cmap='gray_r'); ax[1].set_title('C')
plt.show()