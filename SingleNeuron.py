import numpy as np

# step 1 : define input features ie X
#                 [X1, X2, X3]
input = np.array([2.0,3.0,4.0])
print("X : ",input)

# step 2 : define weight W
#                  [W1 , W2 , W3]
weights = np.array([0.5,0.3,0.2])
print("W : ",weights)

# step 3 : define bias b
#       b
Bias = 1.0
print("b : ",Bias)

# step 4 : calculate weighted sum Z
# z =  X1W1     +   X2W2    +   X3W3    +  b
# z = (2.0*0.5) + (3.0*0.3) + (4.0*0.2) + 1.0

z = np.dot(input,weights)+Bias
print("z : ",z)

# step 5 : activation function (ReLU)
def ReLU(x):
    return max(0,x)

# step 6 : Final output Y
Y = ReLU(z)

print("Y : ",Y)
