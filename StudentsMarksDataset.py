import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
#Dataset
data={
    'Hours':[1,2,3,4,5,6,7,8,9,10],
    'Marks':[25,35,42,50,58,65,72,80,88,95]
}
df=pd.DataFrame(data)
print(df)

#Input and Output
X=df[['Hours']]
Y=df['Marks']


#Train model
model=LinearRegression()

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
#Predict 
hours=float(input("Enter study hours:"))
predicted_marks = model.predict(pd.DataFrame([[hours]], columns=['Hours']))
print("predicted Marks:",predicted_marks[0])

#Graph
plt.scatter(X,Y,color='blue')
plt.plot(X,model.predict(X),color='red')

plt.xlabel("Hours Studied")
plt.ylabel("Marks Obtained")
plt.title("Students Marks Prediction")

plt.show()