
from sklearn.datasets import make_regression
from sklearn.datasets import make_classification

def  datosRegression():
 X_reg, y_reg = make_regression(
    n_samples=500,
    n_features=3,
    noise=15,
    random_state=42
 )
 return X_reg, y_reg


def datosClasificacion():
  X_clf, y_clf = make_classification(
    n_samples=500,
    n_features=5,
    n_informative=4,
    n_redundant=0,
    random_state=42
  )
  return X_clf, y_clf