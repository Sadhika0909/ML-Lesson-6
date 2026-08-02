import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("healthy_diet_calorie_intake.csv")
print(data.head())
print(data.info())

from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()

data["Gender"] = encoder.fit_transform(data["Gender"])
data["Activity_Level"] = encoder.fit_transform(data["Activity_Level"])
data["Diet_Type"] = encoder.fit_transform(data["Diet_Type"])
data["Health_Status"] = encoder.fit_transform(data["Health_Status"])

data = data.drop(columns = 'Person_ID')


x = data[["Age","Gender","Height_cm","Weight_kg","BMI","Activity_Level","Daily_Calorie_Requirement","Daily_Calorie_Consumed","Protein_Intake_g","Carbohydrate_Intake_g","Fat_Intake_g","Water_Intake_Liters","Diet_Type"]]
y = data["Health_Status"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=2)

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators = 100)
classifier.fit(x_train,y_train)

y_pred = classifier.predict(x_test)

from sklearn.metrics import accuracy_score,confusion_matrix

accuracy = accuracy_score(y_test,y_pred)
accuracy = accuracy*100
print("Accuracy =",round(accuracy,2),"%")

matrix = confusion_matrix(y_test,y_pred)
sns.heatmap(matrix, annot = True, fmt= "d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()