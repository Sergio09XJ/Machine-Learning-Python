from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

def regresionLinealSklearn(): 
    return  LinearRegression()

def entrenamientoSklearn(modelo, X,y):
    return modelo.fit(X, y)

def  prediccionSklearn(modelo, X): 
    return modelo.predict(X)


