
import matplotlib.pyplot as plt
# Gráfica 1: Evolución del costo

def EvolucionPerdida(lossEvo): 
  plt.figure(figsize=(8, 4))
  plt.plot(lossEvo, color="crimson", linewidth=2)
  plt.title("Evolución de la perdida ")
  plt.xlabel("Iteraciones")
  plt.ylabel("Valor del costo")
  plt.grid(True, linestyle="--", alpha=0.6)
  plt.tight_layout()
  plt.savefig("graficasCosto/evolucion_costo.png")


# Gráfica 2: Evolución de los parámetros
def EvoluciónParametros(X, y, y_sombrero, y_primero):
   plt.figure(figsize=(8, 5))
   plt.plot(X, y, 'o-', label='Valores reales (y)', linewidth=2)
   plt.plot(X, y_primero, '^:', label='Antes del entrenamiento')
   plt.plot(X, y_sombrero, 's--', label='Después del entrenamiento', markersize=8, fillstyle='none')
   plt.title('Predicciones: Antes vs. Después del Entrenamiento')
   plt.xlabel('X')
   plt.ylabel('y / y_sombrero')
   plt.legend()
   plt.grid(True)
   plt.savefig('graficasCosto/predicciones.png')
