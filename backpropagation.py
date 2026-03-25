import numpy as np 

dL_dz = np.array([[1. ,1. ,1.],
                  [2., 2., 2.],
                  [3., 3., 3.]])

inputs = np.array([[1., 2., 3., 2.5],
                    [2., 5., -1., 2.],
                    [-1.5, 2.7, 3.3, -0.8]])

weights = np.array([[0.2, 0.8, -0.5,1],
                    [0.5, -0.91, -0.26, 0.5],
                    [-0.26, -0.27, 0.17, 0.87]]).T


# calculate the biases 
dbiases = np.sum(dL_dz, axis=0, keepdims=True)
print("THESE ARE THE BAISES OF EACH NEURONS\n",dbiases)


# calculate the loss wrt weights
dweights = np.dot(inputs.T, dL_dz)
print("\nTHESE ARE THE WEIGHT LOSS OF THE NEURONS \n",dweights )


# calculate the loss wrt inputs
dinputs = np.dot(dL_dz, weights.T)
print("\nTHESE ARE THE INPUTS OF EACH NEURON\n",dinputs)