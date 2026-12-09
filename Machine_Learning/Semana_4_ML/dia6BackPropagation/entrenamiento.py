
from neurona import ReLu, neurona

# Creación de la función de Perdida Loss
def funcionPerdida(y, y_sombrero):
    if len(y) != len(y_sombrero):
        raise ValueError("La longitud de las predicciones no coincide la de los targets.")

    suma = 0
    for i in range(len(y)):
      suma += ((y[i] - y_sombrero[i]) ** 2)
    return suma / len(y)


#Funciones de la derivada Parcial
def derivadaParcialPredicción(y, y_sombrero):
   if len(y) != len(y_sombrero):
        raise ValueError("La longitud de las predicciones no coincide la de los targets.")
   derivadasParciales = []
   for i in range(len(y_sombrero)):
      derivadasParciales.append((-2 * (y[i] - y_sombrero[i])))

   return derivadasParciales

def derivadaParciaZ_2(z_2, X, PlPy): 

   derivadasParciales = []
   for i in range(len(X)):
     derivadasParciales.append((z_2[i] ** (1 - 1)) * PlPy[i]) 
   return derivadasParciales

def derivadaParcialA_1(w_2, X):
    derivadasParciales = []
    for i in range(len(X)): 
      derivadasParciales.append(w_2)
    return derivadasParciales
       
       


def derivadaParcialFuncion(X, b_2, b_1, a_1, tipoDerivada):
    derivadasParciales = []
    match tipoDerivada: 
     case 1: 
       for i in range(len(a_1)):
        derivadasParciales.append(a_1[i])
       return derivadasParciales
     case 2:
       for i in range(len(X)):
         derivadasParciales.append(1)
       return derivadasParciales
     case 3: 
       for i in range(len(X)):
        derivadasParciales.append(X[i])
       return derivadasParciales
     case 4:
       for i in range(len(X)):
        derivadasParciales.append(1)
       return derivadasParciales

#Promedio de la derivada Parcial
def promedioDervidadParcial(derivadasP):
    suma = 0
    for i in range(len(derivadasP)):
        suma += derivadasP[i]
    return suma / len(derivadasP)



#Aplicación del fordward pass: 
def fordward(w_1, w_2, b_1, b_2, X):
  z_1 = []
  a_1 = []
  z_2 = []
  y_sombrero = []
  for i in range(2):
    w = w_1 if i == 0 else w_2
    b = b_1 if i == 0 else b_2
    for j in range(len(X)):
     if i == 0:
      z_1.append(neurona(X[j], w, b))
      a_1.append(ReLu(z_1[j]))
     else: 
      z_2.append(neurona(a_1[j], w, b))
      y_sombrero.append(z_2[j])
  return z_1, a_1, z_2, y_sombrero
    
    

# Creación de Backward Pass
def backward(z_1, a_1, z_2, y_sombrero, w_1, b_1, w_2, b_2, y, X):
    
    gradiente = []
    #Calculo de derivadaParcial Loss y Loss
    loss   = funcionPerdida(y, y_sombrero)
    dPLoss = derivadaParcialPredicción(y, y_sombrero)

    #Calculo de la capa 2:
    dpL_dpZ_2 = derivadaParciaZ_2(z_2, X, dPLoss)
    #bifurcaciónUno 
    dpZ2_dpw2 = derivadaParcialFuncion(X, b_2, b_1, a_1, 1)
    gradiente.append(promedioDervidadParcial([dpL_dpZ_2[i] * dpZ2_dpw2[i] for i in range(len(X))]))
    #bifurcaciónDos
    dpZ2_dpb2 = derivadaParcialFuncion(X, b_2, b_1, a_1, 2)
    gradiente.append(promedioDervidadParcial([dpL_dpZ_2[i] * dpZ2_dpb2[i] for i in range(len(X))]))
    
    #Calculo de la capa 1:
    dpZ2_dpa_1 = derivadaParcialA_1(w_2, X)
    dpa1_dpz_1 = [1 if z_1[i] > 0 else 0 for i in range(len(z_1))] 
    dpL_dpZ_1  =[ dPLoss[i] *  dpZ2_dpa_1[i]  * dpa1_dpz_1[i] for i in range(len(X))]

    #bifurcaciónUno 
    dpZ2_dpw1 = derivadaParcialFuncion(X, b_2, b_1, a_1, 3)
    gradiente.append(promedioDervidadParcial([dpL_dpZ_1[i] * dpZ2_dpw1[i] for i in range(len(X))]))

    #bifurcaciónDos 
    dpZ2_dpb1 = derivadaParcialFuncion(X, b_2, b_1, a_1, 4)
    gradiente.append(promedioDervidadParcial([dpL_dpZ_1[i] * dpZ2_dpb1[i] for i in range(len(X))]))
    return gradiente, loss

# Aplicación del desenso de gradiente: 
def desensoGradiente(w_2, b_2, w_1, b_1, alpha, gradiente):
      w_2aux =  w_2 - (alpha * gradiente[0])
      b_2aux =  b_2 - (alpha * gradiente[1])
      w_1aux =  w_1 - (alpha * gradiente[2])
      b_1aux =  b_1 - (alpha * gradiente[3])
      return  w_1aux, b_1aux, w_2aux, b_2aux



