import pandas as pd

pd.set_option("display.max_columns", None)   # todas las columnas
pd.set_option("display.max_rows", None)      # todas las filas
pd.set_option("display.max_colwidth", None)  # textos largos completos (útil para "params")
pd.set_option("display.width", 1000)         # evita que las columnas salten a otra línea


def comparacionEntrenamiento(grid):
  df_resultados = pd.DataFrame(grid.cv_results_)
  cols = ["params",
    "mean_train_accuracy",
    "mean_test_accuracy",
    "mean_train_f1",
    "mean_test_f1",
    "rank_test_f1",]
  print(f"\nTabla de comparación Bosque: {df_resultados[cols].sort_values("rank_test_f1")}\n")
  