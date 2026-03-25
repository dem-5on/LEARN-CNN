import numpy as np

# FINDING THE LOSS WHEN THE TRUE VALUES ARE GIVEN 
# softmax_output = np.array([[0.7, 0.1, 0.2],
#                            [0.1, 0.5, 0.4],
#                            [0.02, 0.9, 0.08]])

# class_target = [0, 1, 1]
# print(softmax_output[[0,1,2], class_target])

# neg_log = -np.log(softmax_output[range(len(softmax_output)), class_target])

# print(neg_log)

# average_loss = np.mean(neg_log)
# print(average_loss)


# IF THE TRUE DATA IS ONE HOT ENCODED YOU CAN USE THE ELEMENT WISE MULTIPLICATION TO CALCULATE THE LOSS

y_true = np.array([[1, 0, 0],
         [0, 1, 0],
         [0, 1, 0]])

y_pred = np.array([[0.7, 0.1, 0.2],
                [0.1, 0.5, 0.4],
                [0.02, 0.9, 0.08]])

# NOw we do element wise multiplcation

true_pred = y_true * y_pred
add_column = np.sum(true_pred, axis=1)
neg_log = - np.log(add_column)
average_loss = np.mean(neg_log)
print("Sum of the matrix :", add_column)
print("Loss for each: ", neg_log)
print("Average loss:", average_loss)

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
    

loss_function = Cross_CategoricalEntropy()
loss = loss_function.calculate(y_pred, y_true)
print("Average for loss class",loss)