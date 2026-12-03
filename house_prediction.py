import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "area": [850, 950, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800,
             1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800,
             2900, 3000, 3200, 3500, 4000],
    "bhk": [1, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 4, 4, 4, 4, 4, 4, 4, 5,
            5, 5, 5, 5, 6],
    "age_year": [15, 12, 10, 8, 7, 10, 6, 5, 4, 8,
                 3, 2, 6, 5, 3, 4, 2, 1, 5, 3,
                 2, 4, 1, 2, 1],
    "price": [2800000, 3200000, 3600000, 4000000, 4300000,
              4800000, 5400000, 5800000, 6300000, 6700000,
              7200000, 7800000, 8400000, 9000000, 9700000,
              10300000, 11000000, 11800000, 12400000, 13200000,
              14000000, 14800000, 16200000, 17800000, 20500000]
})

scaler = MinMaxScaler()

X = scaler.fit_transform(df[["area", "bhk", "age_year"]])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
pre = model.predict(X_test)
score = model.score(X_test, y_test)

print(score)
#user input
user_area=int(input("enter the area :"))
user_bhk=int(input("enter the bhk :"))
user_age_year=float(input("enter the age year of house :"))
new_prediction=pd.DataFrame([[user_area,user_bhk,user_age_year]],columns=["area","bhk","age_year"])
new_convert=scaler.transform(new_prediction)
prediction=model.predict(new_convert)
print("your price is ",prediction[0])

