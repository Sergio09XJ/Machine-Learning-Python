
from dataclasses import dataclass, field 
import numpy as np

@dataclass 
class RegresionLinealGD: 
   __w : list[float] = field(default_factory=list)
   __b : float = 0.0
   __alpha : float  = 0.01
   __epochs : int = 2000
  



   @property 
   def w(self):
    return self.__w

   @w.setter
   def w(self, wNuevo):
       self.__w= wNuevo

   @property 
   def b(self):
     return self.__b
    
   @b.setter
   def b(self, bNuevo):
         self.__b = bNuevo

   @property 
   def alpha(self):
        return self.__alpha
    
   @alpha.setter
   def category(self, alphaNuevo):
        self.__alpha = alphaNuevo

   @property 
   def epochs(self):
        return self.__epochs
    
   @epochs.setter
   def type(self, epochsNuevo):
        self.__epochs  = epochsNuevo

   def ForwardP(self, X): 
     y_sombrero = []
     for i in range(X.shape[0]):
        suma = self.__b
        for j in range(X.shape[1]):
         suma += X[i,j] * self.__w[j] 
        y_sombrero.append(suma) 
     return y_sombrero



   def FuncionMSE(self,y, y_sombrero):
    if len(y_sombrero) != len(y): 
      raise Exception("La longitud de X y yo no coinciden. ")
    suma = 0; 
    for i in range(len(y_sombrero)): 
      suma += ((y[i] - y_sombrero[i]) ** 2)
    return suma / len(y_sombrero)



   def CálculoGradientes(self, y, y_sombrero, X):
    if len(y_sombrero) != len(y): 
      raise Exception("La longitud de X y yo no coinciden. ")
  
    gradienteW = []
    gradienteB = 0.0
    
    for i in range(X.shape[1]):
      sumaAux = 0.0
      for j in range(X.shape[0]):
       sumaAux += ((y_sombrero[j] - y[j]) * X[j,i])
      gradienteW.append((2 * sumaAux)/ len(y))
    
    for j in range(X.shape[0]):
      gradienteB += (y_sombrero[j] - y[j])
    return gradienteW, ((2 * gradienteB)/ len(y))



   def GradientDescent(self, gradienteW, gradienteB):
       for i in range(len(gradienteW)): 
        self.__w[i] = self.__w[i] - (gradienteW[i] * self.__alpha)
       self.__b = self.__b - (gradienteB * self.__alpha)
       return self.__w, self.__b



   def Entrenamiento(self, X, y):
    self.__w = [0.0] * X.shape[1]
    evoLoss = []
    for _ in range(self.__epochs):
      y_sombrero = self.ForwardP(X)
      evoLoss.append(self.FuncionMSE(y, y_sombrero))
      gradienteW, gradienteB = self.CálculoGradientes(y, y_sombrero, X)
      self.GradientDescent(gradienteW, gradienteB)
    evoLoss.append(self.FuncionMSE(y, y_sombrero))
    return y_sombrero, evoLoss
    



   def Prediccion(self, X):
    return self.ForwardP(X)
     
