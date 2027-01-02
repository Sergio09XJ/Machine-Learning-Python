
import numpy as np
import pandas as pd


def generar_dataset_clientes( guardar_csv: bool = False, ruta_csv: str = "dataset_clientes_eda.csv", seed: int = 42) -> pd.DataFrame:
    """Genera el dataset sintetico de 600 filas y 15 columnas para practicar EDA y ML."""
    rng = np.random.default_rng(seed)

    n_unicas = 595
    n_duplicadas = 5  # Total: 600 filas

    # 1. Identificador (sin valor predictivo)
    ids = [f"CLI-{1001 + i}" for i in range(n_unicas)]

    # 2. Edad (simetrica, media ~44)
    edad_real = np.round(
        np.clip(rng.normal(loc=44, scale=12.5, size=n_unicas), 18, 72)
    ).astype(int)

    # 3. Ingresos mensuales (sesgo derecho fuerte + outliers reales VIP)
    ingresos_base = rng.lognormal(mean=9.85, sigma=0.45, size=n_unicas)
    vip_idx = rng.choice(n_unicas, size=10, replace=False)
    ingresos_base[vip_idx] = rng.uniform(85000, 145000, size=10)
    ingresos = np.round(np.clip(ingresos_base, 6500, 150000), 2)

    # 4. Servicio (depende de ingresos)
    servicio = []
    for ing in ingresos:
        if ing < 16000:
            probs = [0.62, 0.30, 0.08]
        elif ing < 30000:
            probs = [0.25, 0.52, 0.23]
        else:
            probs = [0.08, 0.34, 0.58]
        servicio.append(rng.choice(["Basico", "Estandar", "Premium"], p=probs))
    servicio = np.array(servicio)

    # 5. Gasto mensual (relacion lineal fuerte con ingresos + servicio)
    servicio_extra = np.where(
        servicio == "Basico", 180, np.where(servicio == "Estandar", 420, 760)
    )
    gasto_mensual = np.round(
        np.clip(
            180 + 0.032 * ingresos + servicio_extra + rng.normal(0, 180, size=n_unicas),
            250,
            6200,
        ),
        2,
    )

    # 6. Cargo anual estimado (multicolinealidad alta con gasto_mensual)
    cargo_anual_estimado = np.clip(
        np.round(gasto_mensual * 12 + rng.normal(0, 320, size=n_unicas), 2),
        2800,
        None,
    )

    # 7. Horas de uso semanal (relacion NO lineal en U con edad; Pearson ~ 0)
    edad_centrada = (edad_real - 44.0) / 14.0
    horas_uso = np.round(
        np.clip(10.5 + 7.2 * (edad_centrada**2) + rng.normal(0, 3.0, size=n_unicas), 0.5, 42.0),
        1,
    )

    # 8. Nivel de actividad (categorica ordinal derivada de horas_uso)
    horas_ruido = horas_uso + rng.normal(0, 2.2, size=n_unicas)
    nivel_actividad = np.where(
        horas_ruido < 12.0, "Baja", np.where(horas_ruido < 21.0, "Media", "Alta")
    )

    # 9. Meses como cliente
    meses_base = rng.gamma(shape=2.3, scale=11.0, size=n_unicas) + 0.12 * (edad_real - 18)
    meses_cliente = np.round(np.clip(meses_base, 1, 72)).astype(int)

    # 10. Tipo de contrato (depende de antiguedad)
    tipo_contrato = []
    for m in meses_cliente:
        if m < 12:
            probs = [0.76, 0.19, 0.05]
        elif m < 30:
            probs = [0.50, 0.34, 0.16]
        else:
            probs = [0.24, 0.41, 0.35]
        tipo_contrato.append(rng.choice(["Mensual", "Anual", "Bianual"], p=probs))
    tipo_contrato = np.array(tipo_contrato)

    # 11. Metodo de pago (depende de tipo_contrato)
    metodo_pago = []
    for tc in tipo_contrato:
        if tc == "Mensual":
            probs = [0.35, 0.16, 0.24, 0.25]
        elif tc == "Anual":
            probs = [0.42, 0.31, 0.18, 0.09]
        else:
            probs = [0.40, 0.40, 0.14, 0.06]
        metodo_pago.append(
            rng.choice(["Tarjeta", "Domiciliacion", "Transferencia", "Efectivo"], p=probs)
        )
    metodo_pago = np.array(metodo_pago)

    # 12. Tickets de soporte (sesgo derecho + casos extremos reales)
    lam_tickets = (
        0.75
        + 0.70 * (servicio == "Basico")
        + 0.30 * (servicio == "Estandar")
        + 0.45 * (tipo_contrato == "Mensual")
        + 0.40 * (meses_cliente < 10)
    )
    tickets_soporte = rng.poisson(lam=lam_tickets)
    sop_ext = rng.choice(n_unicas, size=6, replace=False)
    tickets_soporte[sop_ext] = rng.integers(8, 13, size=6)

    # 13. Satisfaccion (sesgo izquierdo; baja con tickets_soporte)
    cola_izq = rng.beta(a=5.2, b=1.7, size=n_unicas) * 9.0 + 1.0
    satisfaccion = np.round(
        np.clip(
            cola_izq
            - 0.62 * tickets_soporte
            + 0.35 * (servicio == "Premium")
            + rng.normal(0, 0.55, size=n_unicas),
            1.0,
            10.0,
        ),
        1,
    )

    # 14. Llamadas de retencion (variable confusora)
    lam_llamadas = (
        0.25
        + 0.65 * tickets_soporte
        + 0.90 * (satisfaccion < 5.2)
        + 0.35 * (tipo_contrato == "Mensual")
    )
    llamadas_retencion = np.clip(
        rng.poisson(lam=np.clip(lam_llamadas, 0.1, 8.0)), 0, 10
    )

    # 15. Target binario: abandono (~30%)
    logit_base = (
        0.95 * (tipo_contrato == "Mensual")
        - 0.65 * (tipo_contrato == "Bianual")
        + 0.52 * tickets_soporte
        - 0.42 * (satisfaccion - 6.5)
        - 0.042 * (meses_cliente - 20)
        + 0.45 * (metodo_pago == "Efectivo")
        - 0.30 * (metodo_pago == "Domiciliacion")
        - 0.055 * (horas_uso - 16)
        + 0.25 * (servicio == "Basico")
        + rng.normal(0, 0.65, size=n_unicas)
    )
    prob = 1.0 / (1.0 + np.exp(-(logit_base - 1.0)))
    for shift in np.linspace(-3, 3, 601):
        p_try = 1.0 / (1.0 + np.exp(-(logit_base + shift)))
        if abs(p_try.mean() - 0.305) < 0.005:
            prob = p_try
            break
    abandono = rng.binomial(n=1, p=prob)

    df = pd.DataFrame({
        "id_cliente": ids,
        "edad": edad_real,
        "ingresos_mensuales": ingresos,
        "gasto_mensual": gasto_mensual,
        "cargo_anual_estimado": cargo_anual_estimado,
        "meses_cliente": meses_cliente,
        "horas_uso_semanal": horas_uso,
        "tickets_soporte": tickets_soporte,
        "satisfaccion": satisfaccion,
        "llamadas_retencion": llamadas_retencion,
        "tipo_contrato": tipo_contrato,
        "servicio": servicio,
        "metodo_pago": metodo_pago,
        "nivel_actividad": nivel_actividad,
        "abandono": abandono,
    })

    # Insertar 3 errores de captura en edad (vs. outliers reales en ingresos/tickets)
    err_idx = rng.choice(n_unicas, size=3, replace=False)
    df.loc[err_idx, "edad"] = [-5, 148, 205]

    # Insertar valores faltantes (NaN)
    df.loc[rng.choice(n_unicas, size=30, replace=False), "ingresos_mensuales"] = np.nan
    df.loc[rng.choice(n_unicas, size=36, replace=False), "satisfaccion"] = np.nan
    df.loc[rng.choice(n_unicas, size=12, replace=False), "gasto_mensual"] = np.nan
    df.loc[rng.choice(n_unicas, size=24, replace=False), "metodo_pago"] = np.nan

    # Agregar 5 filas duplicadas exactas y mezclar
    dup_rows = df.sample(n=n_duplicadas, random_state=seed)
    df_final = pd.concat([df, dup_rows], ignore_index=True)
    df_final = df_final.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if guardar_csv:
        df_final.to_csv(ruta_csv, index=False)

    return df_final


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
  dataframe = generar_dataset_clientes()
  print(dataframe.columns)
  print(valoresNum(dataframe))
  print(valoresCat(dataframe))
