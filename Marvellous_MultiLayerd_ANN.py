import numpy as np
import math

#---------------------------------------------
# step 1 : input layer
#---------------------------------------------

x1 = 2.0
x2 = 3.0

print("step 1 : input layer")
print("input features : X (this are the features)")
print(f" x1 = {x1}")
print(f" x2 = {x2}")

#---------------------------------------------
# step 2 : Hidden layer
#---------------------------------------------

print("step 2 : Hidden layer (2 Neurons)")
print("Hidden Neuron 1 ")

w11 = 0.5
w12 = -0.2
b1 = 0.1

print("weights : ")
print(f"w11 = {w11}")
print(f"w12 = {w12}")

print("bias : ")
print(f"b1 = {b1}")

print("weighted sum : ")
print("z1 = (x1*w11) + (x2*w12) + b1")

z1 = (x1 * w11 ) + (x2 * w12) + b1

print("weighted sum : ",z1)

h1 = max(0,z1)

print("output of hidden neuron1 : ",h1)

############################################
print("------------------------")

print("Hidden Neuron 2")

w21 = 0.8
w22 = 0.4
b2 = -0.1

print("weights : ")
print(f"w21 = {w21}")
print(f"w22 = {w22}")

print("bias : ")
print(f"b2 = {b2}")

print("weighted sum : ")
print("z2 = (x1*w21) + (x2*w22) + b2")

z2 = (x1 * w21 ) + (x2 * w22) + b2

print("weighted sum : ",z2)

h2 = max(0,z2)

print("output of hidden neuron1 : ",h2)

#---------------------------------------------
# step 3 : output layer
#---------------------------------------------

w_out1 = 1.0
w_out2 = -1.5
b_out = 0.2


print("step 3 : output layer")

print("weights : ")
print(f"w_out1 = {w_out1}")
print(f"w_out2 = {w_out2}")

print("bias : ")
print(f"b_out = {b_out}")

z_out = (h1 * w_out1) + (h2 * w_out2) + b_out

print("weighted sum : ",z_out)

# sigmoid
z = 1 / (1 + math.exp(-z_out))

print("----------------------------------------")
print("---------Neural Network Summary---------")
print("----------------------------------------")

print("input layer")
print(f"x1 : {x1}")
print(f"x2 : {x2}")

print("hidden layer")
print(f"h1 : {h1}")
print(f"h2 : {h2}")

print("output layer")
print(f"z : {z}")

print("prediction of neural nerwork")

if(z >= 0.5):
    print("predicted as positive class")
else:
    print("predicted as negative class")

