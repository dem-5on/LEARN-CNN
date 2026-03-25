import numpy as np

# A single neuron with 3 inputs, weights and bias
inputs = [1, 2, 3]
weight = [0.6, -1.0, 0.3]
bias = 2


#CODING A SINGLE NEURON WITH NUMPY 
neuron = np.dot(inputs, weight) + bias
print(f"A single neuron output is : {neuron}")