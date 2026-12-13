import matplotlib.pyplot as plt
import os 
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



# Gráfica 2: Comparación de predicciones por muestra
def ComparacionPredicciones(y, y_sombreroPropio, y_sombreroSklearn):
    os.makedirs('graficasCosto', exist_ok=True)
    
    plt.figure(figsize=(9, 5))
    plt.plot(y, 'o-', label='Valores reales (y)', linewidth=2)
    plt.plot(y_sombreroPropio, '^:', label='Predicción Propia', markersize=7)
    plt.plot(y_sombreroSklearn, 's--', label='Predicción sklearn', markersize=8, fillstyle='none')
    
    plt.title('Predicciones Propias vs Predicciones sklearn')
    plt.xlabel('Índice de muestra (Test)')
    plt.ylabel('Valor de y')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    
    plt.savefig('graficasCosto/prediccionesComparacion.png', dpi=300)
    plt.close()
