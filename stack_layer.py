import numpy as np


def stacked_layer(layer_output, weights, bias):
    # USING NUMPY TO CALCULATE THE OUTPUT OF A LAYER
    layer = np.dot(weights, np.array(layer_output)) + bias
    return layer


def main():
    inputs = [1, 2, 3, 1.2]

    bias = [3, 3, 3, 1]
    bias2 = [1, 2, 0.5, 0.7]
    bias3 = [-0.3, -0.9, -0.7, 0.25]
    bias4 = [0.5, 0.1, 0.2, 0.3]
    bias5 = [0.1, 0.2, 0.3, 0.4]

    weights = [[0.3, 0.7, 0.8, 3],
            [3, 1, 2, 6],
            [-3, 1.1, 0.9, 3],
            [-1, 0.1, 3, 3]
    ]
    weights2 =[[3, 1, 2, 6],
            [0.3, 0.7, 0.8, 3],
            [-1, 0.1, 3, 3],
            [-3, 1.1, 0.9, 3]
            ]
    weights3 = [[ 3.2,  3.0,  5.4, -1.5],
                [-9.5,  1.3, -1.4, 2.1],
                [ 1.2, -1.1,  1.0, 0.5],
                [ 2.3,  5.5,  6.5, -0.8]]
    
    weights4 = [[-1.2, 0.5, 3.2, 1.0],
                [ 0.3, 0.7, 0.8, 3],
                [-1, 0.1, 3, 3],
                [-3, 1.1, 0.9, 3]] 
    
    weights5 = [[-1.2, 0.5, 3.2, 1.0],
                [ 0.3, 0.7, 0.8, 3],
                [-1, 0.1, 3, 3],
                [-3, 1.1, 0.9, 3]]


    layer1 = stacked_layer(inputs, weights, bias)
    print(f"Layer1 output: {layer1}")

    layer2 = stacked_layer(layer1, weights2, bias2)
    print(f"Layer2 output: {layer2}")

    layer3 = stacked_layer(layer2, weights3, bias3)
    print(f"Layer2 output: {layer3}")

    layer4 = stacked_layer(layer3, weights4, bias4)
    print(f"Layer2 output: {layer4}")

    layer5 = stacked_layer(layer4, weights5, bias5)
    print(f"Layer2 output: {layer5}")

main()


