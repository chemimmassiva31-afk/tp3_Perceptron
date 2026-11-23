import numpy as np
import matplotlib.pyplot as plt

# 1pixel noir,0pixel blanc
A = np.array([[0,1,1,0],
              [1,0,0,1],
              [1,1,1,1],
              [1,0,0,1],
              [1,0,0,1]])
C = np.array([[0,1,1,1],
              [1,0,0,0],
              [1,0,0,0],
              [1,0,0,0],
              [0,1,1,1]])
fig, ax = plt.subplots(1, 2)
ax[0].imshow(A, cmap='gray_r'); ax[0].set_title('A') 
ax[1].imshow(C, cmap='gray_r'); ax[1].set_title('C')
plt.show()