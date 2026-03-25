import numpy as np
from nnfs.datasets import spiral_data 


class Dense_Layer:

    # Initialization method
    def __init__(self, inputs, neurons):
        self.weights = 0.001 * np.random.randn(inputs, neurons)
        self.bias = np.zeros((1, neurons))

    # Forward method
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.bias
    
    def backward(self, dL_dz):
        self.dweights = np.dot(self.inputs.T, dL_dz)

        self.dinputs = np.dot(dL_dz, self.weights.T)

        self.dbias = np.sum(dL_dz, axis=0, keepdims=True)
    

class Activation_ReLU:

    def forward_relu(self, inputs):

        # leaky relu( I did not use the actual relu,leaky relu prevents ouputs from being larg negative nums)
        self.inputs = inputs
        self.output = np.where(inputs > 0, inputs, 0.001*inputs)
    
    def backward_relu(self, dL_dz):
        # we make a copy of original values since we are going to modify them
        self.dinputs = dL_dz.copy()

        # zero gradient if the input value is less than/ equal to zero
        self.dinputs[self.inputs <= 0 ] = 0
    

class Softmax:

    def forward(self, inputs):
        # finding the maximum value in each row and subtracting it from each number in that row
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))

        # calculating the probabilities 
        probability = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probability
        return self.output


class Loss:
    def calculate(self, output, y):
        sample_loss = self.forward(y, output)

        data_loss = np.mean(sample_loss)

        return data_loss


class Cross_CategoricalEntropy(Loss):
    def forward(self, y_true, y_pred):
        sample = len(y_pred)

        y_pred_clipped = np.clip(y_pred, 1e-7,1-1e-7)

        # when the raw values are given
        if len(y_true.shape) == 1:
            confidence = y_pred_clipped[range(sample), y_true]
        
        # when values are in one-hot encoded format
        elif len(y_true.shape) == 2:
            confidence = np.sum(y_true * y_pred_clipped, axis=1)

        neg_log = - np.log(confidence)

        return neg_log
    
    def backward_pass(self, dL_dz, y_true):
        samples = len(dL_dz)
        labels = len(dL_dz[0])

        # if data are sparse turn them into one-hot-encoding
        if len(y_true.shape) == 1:
            y_true = np.eye(labels)[y_true]
        
        # calculate the gradient
        self.dinputs = -y_true / dL_dz

        #Normalize gradient
        self.dinputs = self.dinputs / samples

        return self.dinputs
    

class Activation_softmax_loss_entropy:
    # Creates activation and loss function object
    def __init__(self):
        self.activation = Softmax()
        self.loss = Cross_CategoricalEntropy()

    # Forward pass
    def forward(self, inputs, y_true):
        # output layer activation function
        self.activation.forward(inputs)

        # set the output 
        self.output = self.activation.output
        # calculate the return loss value
        return self.loss.calculate(self.output, y_true)

    # Backward pass
    def backward(self, dL_dz, y_true):
        # number of samples 
        samples = len(dL_dz)
        # if lables are one-hot encoded,
        # turn them into descrete values 
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)

        # copy so we can safwly modify
        self.dinputs = dL_dz.copy()
        # calculate gradient
        self.dinputs[range(samples), y_true] -= 1
        # normalize gradient 
        self.dinputs = self.dinputs / samples


class Gradient_Descent:
    def __init__(self, learning_rate=1., decay=0.):

        # Initializations params 
        # Learning rate of 1. is default for this optimizer
        self.learning_rate = learning_rate
        self.decay = decay 
        self.current_learning_rate = learning_rate
        self.iterations = 0

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * \
            (1./ (1. + self.decay * self.iterations))
            

    def update_params(self, layer):

        # calculate the GD for the weights in a particular layer
        layer.weights += -self.current_learning_rate * layer.dweights

        # calculate the GD for biases in a layer
        layer.bias += -self.current_learning_rate * layer.dbias

    
    def post_update_params(self):
        self.iterations += 1

    

class Gradient_Adagrad:

    def __init__(self, learning_rate=1., decay=0., epsilon=1e-7):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 1 
        self.epsilon = epsilon

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * \
            (1./ (1. + self.decay * self.iterations))
        

    # update parameters 
    def update_params(self, layer):

        # if layer does not have cached arrays, create them and fill with zeros
        if not hasattr(layer, 'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.bias)

        # Accumulate the squared gradients
        layer.weight_cache += layer.dweights**2
        layer.bias_cache += layer.dbias**2

        # SGD parameter update + normalization with square rooted cache
        #weights 
        layer.weights += -self.current_learning_rate * layer.dweights/ \
            (np.sqrt(layer.weight_cache) + self.epsilon)

        #biases
        layer.bias += -self.current_learning_rate * layer.dbias/ \
            (np.sqrt(layer.bias_cache) + self.epsilon)
        
        
    # call once after any parameter update 
    def post_update_params(self):
        self.iterations += 1




X, y = spiral_data(samples=100, classes=3)

# Creating the first layer with 2 input and 64 neurons 
layer1 = Dense_Layer(2, 64)

# Initializing the relu activation function
activation = Activation_ReLU()

# Creating the second layer with 64 inputs and 3 neurons
layer2 = Dense_Layer(64,3)

# Initializing the Categorical cross entropy loss and softmax
loss_activation = Activation_softmax_loss_entropy()

# Create optimizer
optimizer = Gradient_Adagrad(decay=1e-3)


for epoch in range(10001):

    # perform forward pass 
    layer1.forward(X)

    # pass layer1 output to activateion
    activation.forward_relu(layer1.output)

    # pass output of activation relu to the next layer
    layer2.forward(activation.output)

    # pass output to loss function
    loss = loss_activation.forward(layer2.output, y)

    # Calculate the accuracy of activation2 
    prediction = np.argmax(loss_activation.output, axis=1)

    if len(y.shape) == 2:
        y = np.argmax(y, axis=1)

    accuracy = np.mean(prediction==y)

    if not epoch % 100:
        print(f"epoch: {epoch} " +
              f"acc: {accuracy:.3f} "+
              f"loss: {loss:.3f}")
        
    # Backward pass
    loss_activation.backward(loss_activation.output, y)
    layer2.backward(loss_activation.dinputs)
    activation.backward_relu(layer2.dinputs)
    layer1.backward(activation.dinputs)

    # update weights 
    optimizer.pre_update_params()
    optimizer.update_params(layer1)
    optimizer.update_params(layer2)
    optimizer.post_update_params()