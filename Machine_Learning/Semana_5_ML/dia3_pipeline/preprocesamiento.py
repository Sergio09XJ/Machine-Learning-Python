from datasets import tablaDatos, featuresTargets, trainTest

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def valNumericosPipe():
    return Pipeline([
                    ("sustitutor",SimpleImputer(strategy="median")),
                    ("escalad", StandardScaler())
                   ])

def valoresCategoricosPipe():
    return Pipeline([
                    ("sustitutor",SimpleImputer(strategy="most_frequent")),
                    ("codif", OneHotEncoder(handle_unknown="ignore"))
                   ])


def preprocesamientofunc(valNumPipe, valCatPipe):
     columns_num = ['edad', 'ingresos', 'meses_cliente']
     columns_cat = ['tipo_contrato', 'servicio', 'metodo_pago']

     return ColumnTransformer([
                              ("nums", valNumPipe, columns_num),
                              ("cat",  valCatPipe, columns_cat)
                              ])
    