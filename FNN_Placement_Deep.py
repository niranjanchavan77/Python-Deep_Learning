#----------------------------------------------
#   Deep Learning pipeline
#----------------------------------------------
# 1.  Read the data from .csv
# 2.  Data Analysis(EDA)
# 3.  Preprocessing
# 4.  TRain Test Split
# 5.  Features Scaling
# 6.  FNN Model Training
# 7.  Model Evaluation
# 8.  Graphical Representation
# 9.  Model Precervation
# 10. Model loading and preserve
# 11. Test unseen data
#----------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

#----------------------------------------------
# step 1. Read the data from .csv
#----------------------------------------------

print("step 1. Read the data from .csv")

data = pd.read_csv("placement_data.csv")

print("complete dataset : ")
print(data)

#----------------------------------------------
# step 2.  Data Analysis(EDA)
#----------------------------------------------

print("2.  Data Analysis(EDA)")

print("first five rows : ")
print(data.head())

print("columns name :")
print(data.columns)

print("shape of dataset :")
print(data.shape)

print("statictical summary : ")
print(data.describe())

#----------------------------------------------
# step 3.  Preprocessing
#----------------------------------------------

print("step 3.  Preprocessing")

X = data[['Aptitude', 'Coding', 'Communication', 'Academics', 'Internship']]

Y = data['Placed']

print("input features : ")
print(X.head())

print("Target : ")
print(Y.head())

#----------------------------------------------
# step 4.  TRain Test Split
#----------------------------------------------

print("step 4.  TRain Test Split")
X_train , X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.30,random_state=42)

print("training input shape : ",X_train.shape)
print("testing input shape : ",X_test.shape)
print("training output shape : ",Y_train.shape)
print("testing output shape : ",Y_test.shape)

#----------------------------------------------
# step 5.  Features Scaling
#----------------------------------------------

print("step 5.  Features Scaling")

scalar = StandardScaler()

X_train_scaled = scalar.fit_transform(X_train)
X_test_scaled = scalar.fit_transform(X_test)

print("scaled training data : ")
print(X_train_scaled[:5])

#----------------------------------------------
# step 6.  FNN Model Training
#----------------------------------------------

print("step 6.  FNN Model Training")

model = MLPClassifier(
    hidden_layer_sizes =(8,4),
    activation= 'relu',
    solver= 'adam',
    max_iter= 1000,
    random_state= 42
)

print(model)

print("train the model")

model.fit(X_train_scaled,Y_train)

print("model training completed")

#----------------------------------------------
# step 7.  Model Evaluation
#----------------------------------------------

print("step 7.  Model Evaluation")

Y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(Y_test,Y_pred)
print("accuracy is : ",accuracy)

cm = confusion_matrix(Y_test,Y_pred)
print("confusion matirx : ",cm)

print("predict the probability : ")
Y_prob = model.predict_proba(X_test_scaled)

print(Y_prob[:5])

#----------------------------------------------
# step 9.  Model Precervation
#----------------------------------------------

print("step 9.  Model Precervation")

joblib.dump(model,"Placement_FNN_model.pkl")
joblib.dump(scalar,"Placement_Scalar.pkl")

print("model at scalar gets dump succesfully")

#----------------------------------------------
# step 10. Model loading and preserve
#----------------------------------------------

print("step 10. Model loading and preserve")

loaded_model = joblib.load("Placement_FNN_model.pkl")
loaded_scalar = joblib.load("Placement_Scalar.pkl")

print("model gets loaded succesfully")


#----------------------------------------------
# step 11. Test unseen data
# Aptitude :        70
# coding :          75
# communication :   80
# acadamics :       85
# internship :      1
#----------------------------------------------

new_student = pd.DataFrame([[70,75,80,85,1]], columns=['Aptitude', 'Coding', 'Communication', 'Academics', 'Internship'])

new_student_scaled = loaded_scalar.transform(new_student)

new_prediction = loaded_model.predict(new_student_scaled)

new_probability = loaded_model.predict_proba(new_student_scaled)

print("new student data : ")
print(new_student)

print("prediction probability : ",new_probability)

if(new_prediction[0] == 1):
    print("prediction : placed")
else:
    print("prediction : not placed")