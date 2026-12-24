from sklearn.pipeline import Pipeline
from sklearn.preprocessing  import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def pipeNum(): 
     return Pipeline ([
                        ("corrector", SimpleImputer(strategy="median")),
                        ("escalado", StandardScaler())
                      ])

def pipeCater():
    return Pipeline ([
                        ("corrector", SimpleImputer(strategy="most_frecuent")),
                        ("codificacion", OneHotEncoder(handle_unknown="ignore"))
                      ])

def transformacion(): 
    numericas   = ['edad', 'ingresos', 'meses_cliente', 'abandono']
    categoricas = ['tipo_contrato', 'servicio', 'metodo_pago']
    return ColumnTransformer ([
                              ("pipeNum", pipeNum(), numericas),
                              ("pipeCater", pipeCater(), categoricas)
                              ])