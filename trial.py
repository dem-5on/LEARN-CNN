import numpy as np

# weights = np.array([-3.0, -1.0, 2.0])
# bias = 1.0
# inputs =  np.array([1.0, -2.0, 3.0])
# target_output = 0.0
# learning_rate = 0.001

# def relu(x):
#   return np.maximum(0,x)

# def relu_derivative(x):
#   return np.where(x > 0, 1.0, 0.0)


# for iterations in range(200):
    
#   # forward pass
#   linear_pass = np.dot(weights, inputs) + bias
#   output = relu(linear_pass)
#   loss = (output - target_output)**2

#   # backward pass
#   dloss_doutput = 2*(output - target_output)
#   doutput_dlinear = relu_derivative(linear_pass)
#   dlinear_dweight = inputs
#   dlinear_dbias = 1.0

#   dloss_dlinear = dloss_doutput * doutput_dlinear 
#   dloss_dweight = dloss_dlinear * dlinear_dweight
#   dloss_dbias = dloss_dlinear * dlinear_dbias

#   # update weights and bises
#   weights -= dloss_dweight * learning_rate
#   bias -= dloss_dbias * learning_rate
#   print(f"Iterations: {iterations}, Loss: {loss}")

# print("Final weights:", weights)
# print("Final bias", bias)



inputs = np.array([1,2,3,4])

weights = np.array([[0.1, 0.2, 0.3, 0.4],
                   [0.5, 0.6, 0.7, 0.8],
                   [0.9, 1.0, 1.1, 1.2]])

bias = np.array([0.1, 0.2, 0.3])

learning_rate = 0.001


def relu(x):
    return np.maximum(x,0)

def relu_derivative(x):
    return np.where(x>0,1.0, 0.0)

for iterations in range(200):
    
  #forward pass
  z = np.dot(weights, inputs) + bias
  a = relu(z)
  y = np.sum(a)

  # loss 
  loss = y**2

  # backward pass 
  dL_dy = 2*y  # gradient of loss wrt y
  dy_da = np.ones_like(a)    # gradient of y wrt a(relu)
  da_dz = relu_derivative(z)     # gradient of a wrt z
  dL_dz = dL_dy * dy_da * da_dz
  dL_dw = np.outer(dL_dz, inputs)

  dL_db = dL_dz     # gradient of bias wrt z

  # updating the weights and biases 
  weights -= learning_rate * dL_dw
  bias -= learning_rate * dL_db

  if iterations % 20 == 1:
     print("Iteration:", iterations, "Loss:", loss)

# Final weights and loss
print("Final weights:\n", weights)
print("Final biases:\n", bias)



