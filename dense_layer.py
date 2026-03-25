import nnfs
import numpy as np
from nnfs.datasets import spiral_data, vertical_data

nnfs.init()

class Dense:
    def __init__(self, inputs, neuron):
        self.weight = 0.01*np.random.randn(inputs, neuron)
        self.bias = np.zeros((1, neuron))

    
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weight) + self.bias
        return self.output
    

    def backward(self, dL_dz):
        #Gradient on parameters 
        self.dweights = np.dot(self.inputs.T, dL_dz)

        self.dinputs = np.dot(dL_dz, self.weight.T)

        self.dbiases = np.sum(dL_dz, axis=0, keepdims=True)





class Activation_ReLu:

    def forward(self, inputs):

        #RELU
        # self.output = np.maximum(0,input)

        # Leaky relu
        self.output = np.where(inputs > 0, inputs, 0.001 * inputs)
        return self.output
    
    def backward(self, dL_dz):
        # we make a copy of the original variable bc we are going to modify it.
        self.inputs = dL_dz.copy()

        # zero gradient where input value is less than/ equal to zero
        self.output = self.inputs[self.inputs <= 0 ] = 0
        return self.output

class Softmax:

    def forward(self, input):
        # finding the maximum value in each row and suntracting it from each number in that row
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))

        # calculating the probabilities 
        probability = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = np.argmax(probability, axis=1)
        self.output = probability
        return self.output


class Loss:
    def calculate(self, output, y):
        sample_loss = self.forward(output, y)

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



class Accuracy:
    def calculate(self, output, y):
        predictions = np.argmax(output, axis=1)

        if len(y.shape) == 2:
            y = np.argmax(y, axis=1)

        accuracy = np.mean(predictions == y)

        return accuracy
    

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
        self.inputs = dL_dz.copy()
        # calculate gradient
        self.dinputs[range(samples), y_true] -= 1
        # normalize gradient 
        self.dinputs = self.dinputs / samples


X, y = spiral_data(samples=100, classes=3)
class_targets = [0, 1, 1]

# CReating the first layer with 2 input and 3 neurons 
layer1 = Dense(2, 3)

# Initializing the relu activation function
activation1 = Activation_ReLu()

# Creating the second layer with 3 inputs and 3 neurons
layer2 = Dense(3,3)

# INitializing the Categorical cross entropy loss 
loss_function = Cross_CategoricalEntropy()

# Initializing the softmax activation function.
activation2 = Softmax()

# Initial variables
lowest_loss = 999999
layer1_weights = layer1.weight.copy()
layer1_biases = layer1.bias.copy()
layer2_weights = layer2.weight.copy()
layer2_biases = layer2.bias.copy()

for iteration in range(100000):

    # updating the weights and biases of the layers by adding a small random value to them
    layer1.weight += 0.05 * np.random.randn(2,3)
    layer1.bias += 0.05 * np.random.randn(1,3)
    layer2.weight += 0.05 * np.random.randn(3,3)
    layer2.bias += 0.05 * np.random.randn(1,3)

    # Forward pass --- pass in the input values into the first layer
    layer1.forward(X)

    # Feeding the output of the first layer into the relu activation function
    activation1.forward(layer1.output)

    # Feeding the output of the relu into the second layer
    layer2.forward(activation1.output)

    # Finally feeding the output of the second layer into the softmax activation function for final output
    output = activation2.forward(layer2.output)

    # Passing the output of the softmax into the calculate method in the loss function to get the avaerage data
    data_loss = loss_function.calculate(y, output)

    # Caculating the accuracy of the model
    accuracy_function = Accuracy()
    accuracy = accuracy_function.calculate(output, y)
    
    if data_loss < lowest_loss:
        print("New set of weights found, iterations:", iteration, "Loss:",data_loss, "Accuracy:",accuracy)
        layer1_weights = layer1.weight.copy()
        layer1_biases = layer1.bias.copy()
        layer2_weights = layer2.weight.copy()
        layer2_biases = layer2.bias.copy()
        lowest_loss = data_loss
    else:
        layer1.weight = layer1_weights.copy()
        layer1.bias = layer1_biases.copy()
        layer2.weight = layer2_weights.copy()
        layer2.bias = layer2_biases.copy()

# print("Softmax output")
# print(output[:5])
# print("Average Loss: ", data_loss)
# print("Accuracy: ", accuracy)