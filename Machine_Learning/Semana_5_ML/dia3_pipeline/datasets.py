import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def datasets():
 np.random.seed(42)
 n = 500
 data = {
    "edad": np.random.randint(18, 70, n),
    "ingresos": np.random.randint(8000, 60000, n),
    "meses_cliente": np.random.randint(1, 60, n),
    "tipo_contrato": np.random.choice(
        ["Mensual", "Anual", "Bienal"], n
    ),
    "servicio": np.random.choice(
        ["Basico", "Premium", "Empresarial"], n
    ),
    "metodo_pago": np.random.choice(
        ["Tarjeta", "Transferencia", "Efectivo"], n
    ),
    "abandono": np.random.choice(
        [0, 1], n, p=[0.75, 0.25]
    )
 }

  
 df = pd.DataFrame(data)
 # Introducir valores faltantes
 df.loc[np.random.choice(n, 25, replace=False), "edad"] = np.nan
 df.loc[np.random.choice(n, 20, replace=False), "ingresos"] = np.nan
 df.loc[np.random.choice(n, 15, replace=False), "servicio"] = np.nan
 return  pd.DataFrame(df)

dataframe = datasets()
print(dataframe)


def valoresNaN(dataframe):
    return dataframe.isna().sum()

print(valoresNaN(dataframe))
print(f"\nColumnas númericas:  \n {dataframe.select_dtypes(include="number").columns}")
print(f"\nColumnas no númericas:  \n {dataframe.select_dtypes(include="str").columns}")

def featuresTargets(dataframe): 
    X = dataframe.drop(column="abandono")
    y = dataframe["abandono"]
    return X, y

def trainTest(X, y):
    return train_test_split(X, y, random_state=42, stratify=y)