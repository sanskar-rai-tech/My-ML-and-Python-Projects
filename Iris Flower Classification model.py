import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = {
    "Sepal_Length": [5.1,4.9,4.7,4.6,5.0,5.4,4.6,5.0,4.4,4.9,
                     5.4,4.8,4.8,4.3,5.8,5.7,5.4,5.1,5.7,5.1,
                     5.0,5.4,5.1,4.6,5.1,5.0,5.2,5.2,4.7,4.8,
                     6.4,6.9,6.5,5.7,6.3,6.6,5.9,6.0,6.1,5.6,
                     5.9,6.1,6.2,6.0,6.3,5.8,6.5,7.1,6.3,6.6],

    "Sepal_Width": [3.5,3.0,3.2,3.1,3.6,3.9,3.4,3.4,2.9,3.1,
                    3.7,3.4,3.0,3.0,4.0,4.4,3.9,3.5,3.8,3.8,
                    3.4,3.7,3.3,3.6,3.7,3.0,3.4,3.5,3.2,3.1,
                    3.2,3.1,2.8,2.8,3.3,2.9,3.0,2.9,2.9,3.0,
                    3.0,2.9,2.9,2.7,2.9,2.7,3.0,3.0,2.5,2.9],

    "Petal_Length": [1.4,1.4,1.3,1.5,1.4,1.7,1.4,1.5,1.4,1.5,
                     1.5,1.6,1.4,1.1,1.2,1.5,1.3,1.4,1.7,1.5,
                     1.6,1.5,1.4,1.0,1.6,1.6,1.5,1.5,1.6,1.6,
                     4.5,4.9,4.6,4.5,4.7,4.4,4.2,4.0,4.6,4.5,
                     4.5,4.7,4.3,4.5,4.6,4.1,4.6,4.9,4.7,4.4],

    "Petal_Width": [0.2,0.2,0.2,0.2,0.2,0.4,0.3,0.2,0.2,0.1,
                    0.2,0.2,0.1,0.1,0.2,0.4,0.4,0.3,0.3,0.3,
                    0.2,0.4,0.2,0.2,0.2,0.2,0.2,0.2,0.2,0.2,
                    1.5,1.5,1.5,1.3,1.6,1.4,1.5,1.3,1.5,1.5,
                    1.3,1.4,1.3,1.5,1.3,1.0,1.5,1.7,1.5,1.4],

    "Species": ["Setosa"] * 25 + ["Versicolor"] * 25
}
df = pd.DataFrame(data)
scaler=StandardScaler()
convert=scaler.fit_transform(df[["Sepal_Length","Sepal_Width","Petal_Length","Petal_Width"]])
X=convert
y=df["Species"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(X_train,y_train)
prediction=model.predict(X_test)
score=model.score(X_test,y_test)
print("Score :",score)
#user input
print("Iris Flower Classification ")
sepal_length=float(input("Enter The Sepal Length :"))
sepal_width=float(input("Enter tha Sepal Width :"))
petal_length=float(input("Enter The Petal Length :"))
petal_width=float(input("Enter THe Petal Width :"))
new_data=pd.DataFrame([[sepal_length,sepal_width,petal_length,petal_width]],columns=["Sepal_Length","Sepal_Width","Petal_Length","Petal_Width"])
new_convert=scaler.transform(new_data)
new_prediction=model.predict(new_convert)
print("Species type is a :",new_prediction[0])