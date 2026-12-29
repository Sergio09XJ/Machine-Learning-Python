
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def generar_dataset_abandono(n_filas: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 1. Variables predictoras (X) con distribuciones realistas
    edad = np.clip(rng.normal(loc=38, scale=12, size=n_filas), 18, 72).round()
    ingresos = np.clip(
        rng.normal(loc=18000, scale=6500, size=n_filas) + (edad - 38) * 180,
        6500,
        55000,
    ).round(-2)
    meses_cliente = np.clip(
        rng.gamma(shape=2.0, scale=12.0, size=n_filas), 1, 72
    ).round()

    tipo_contrato = rng.choice(
        ["Mensual", "Anual", "Bianual"], size=n_filas, p=[0.50, 0.30, 0.20]
    )
    servicio = rng.choice(
        ["Basico", "Estandar", "Premium"], size=n_filas, p=[0.40, 0.35, 0.25]
    )
    metodo_pago = rng.choice(
        ["Efectivo", "Debito", "Credito", "Domiciliacion"],
        size=n_filas,
        p=[0.30, 0.25, 0.25, 0.20],
    )

    df = pd.DataFrame({
        "edad": edad,
        "ingresos": ingresos,
        "meses_cliente": meses_cliente,
        "tipo_contrato": tipo_contrato,
        "servicio": servicio,
        "metodo_pago": metodo_pago,
    })

    # 2. Relación real X -> y mediante log-odds (riesgo de abandono)
    efecto_contrato = df["tipo_contrato"].map({
        "Mensual": 1.15,
        "Anual": -0.55,
        "Bianual": -1.35,
    })
    efecto_servicio = df["servicio"].map({
        "Basico": 0.35,
        "Estandar": -0.05,
        "Premium": -0.40,
    })
    efecto_pago = df["metodo_pago"].map({
        "Efectivo": 0.80,
        "Debito": 0.10,
        "Credito": -0.25,
        "Domiciliacion": -0.85,
    })

    # Interacciones no lineales (útiles para que Árbol/Random Forest detecten patrones extra)
    desajuste_precio = (
        (df["servicio"] == "Premium") & (df["ingresos"] < 13000)
    ).astype(float) * 1.25
    riesgo_temprano = (
        (df["tipo_contrato"] == "Mensual") & (df["meses_cliente"] <= 6)
    ).astype(float) * 0.85

    logit = (
        -1.20
        + efecto_contrato
        + efecto_servicio
        + efecto_pago
        - 0.045 * (df["meses_cliente"] - 18)
        - 0.25 * ((df["ingresos"] - 18000) / 7000)
        - 0.015 * (df["edad"] - 38)
        + desajuste_precio
        + riesgo_temprano
        + rng.normal(loc=0.0, scale=0.75, size=n_filas)  # Factores no observados
    )

    prob_abandono = 1.0 / (1.0 + np.exp(-logit.to_numpy()))
    df["abandono"] = rng.binomial(n=1, p=prob_abandono).astype(int)

    # 3. Valores faltantes (NaN) SOLO en X, después de calcular y
    tasas_nan = {
        "edad": 0.05,
        "ingresos": 0.06,
        "meses_cliente": 0.03,
        "tipo_contrato": 0.03,
        "servicio": 0.04,
        "metodo_pago": 0.04,
    }
    for col, tasa in tasas_nan.items():
        mask = rng.random(n_filas) < tasa
        df.loc[mask, col] = np.nan

    return df

def balanceY(dataframe):
     return dataframe["abandono"].value_counts(normalize="True") * 100


def targetsFeatures(dataframe): 
    return dataframe.drop(columns=["abandono"]), dataframe["abandono"]

def Split(X, y):
   return train_test_split(X, y, random_state=42, stratify=y)

def valoresNum(dataframe):
    return dataframe.select_dtypes(include="number").columns

def valoresCat(dataframe):
    return dataframe.select_dtypes(exclude="number").columns


if __name__ == "__main__":
  print(valoresNum(generar_dataset_abandono()))
  print(valoresCat(generar_dataset_abandono()))