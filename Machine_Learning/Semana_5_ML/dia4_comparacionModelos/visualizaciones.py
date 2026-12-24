import matplotlib.pyplot as plt




def tablaComparativa(tablaValuacion):
  tablaValuacion.plot(kind="bar")
  plt.title("Comparación de modelos")
  plt.ylabel("Valor")
  plt.ylim(0, 1)
  plt.xticks(rotation=0)
  plt.tight_layout()
  plt.savefig("metrica/comparacion_modelos.png", bbox_inches="tight")
  plt.close()

