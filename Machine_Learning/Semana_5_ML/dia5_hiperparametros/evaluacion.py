import pandas as pd

def comparacionEntrenamientoV(gridVecinos):
  df_resultadosV = pd.DataFrame(gridVecinos.cv_results_)
  cols = ["params", "mean_test_accuracy", "mean_test_f1", "rank_test_f1"]
  print(f"\nTabla de comparación Vecinos: {df_resultadosV[cols].sort_values("rank_test_f1")}\n")

def comparacionEntrenamientoB(gridBosque):
  df_resultadosB = pd.DataFrame(gridBosque.cv_results_)
  cols = ["params", "mean_test_accuracy", "mean_test_f1", "rank_test_f1"]
  print(f"\nTabla de comparación Bosque: {df_resultadosB[cols].sort_values("rank_test_f1")}\n")

def comparacionEntrenamientoA(gridArbol):
  df_resultadosA = pd.DataFrame(gridArbol.cv_results_)
  cols = ["params", "mean_test_accuracy", "mean_test_f1", "rank_test_f1"]
  print(f"\nTabla de comparación Arbol{df_resultadosA[cols].sort_values("rank_test_f1")}\n")


    