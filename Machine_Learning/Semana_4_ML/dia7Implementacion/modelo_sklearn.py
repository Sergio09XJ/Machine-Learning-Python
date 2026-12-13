from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

def regresionLinealSklearn(): 
    return  LinearRegression()

def entrenamientoSklearn(X,y):
    return model.fit(X, y)

def  prediccionSklearn(modelo, X): 
    return modelo.predict(X)


