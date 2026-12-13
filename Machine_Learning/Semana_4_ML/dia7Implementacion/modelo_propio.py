
from dataclasses import dataclass, field 

@dataclass 
class RegresionLinealGD: 
   __w : float
   __b : float
   __alpha : float 
   __epochs : int
  

   """def __post_init__(self):"""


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

   def ForwardP(X): 
     y_sombrero = []
     for i in range (len(y)):
        y_sombrero.append((self.__w * X[i]) + self.__b) 
     return y_sombrero



   def FuncionMSE(y, y_sombrero):
    if len(y_sombrero) != len(y): 
      raise Exception("La longitud de X y yo no coinciden. ")
    suma = 0; 
    for i in range(y_sombrero): 
      suma += ((y[i] - y_sombrero[i]) ** 2)
    return suma / len(y_sombrero)



   def CálculoGradientes(y, y_sombrero, X):
    if len(y_sombrero) != len(y): 
      raise Exception("La longitud de X y yo no coinciden. ")
  
    gradienteW = 0
    gradienteB = 0
    for i in range(y_sombrero): 
      gradienteW += ((y_sombrero[i] - y[i]) * X[i])
      gradienteB += (y_sombrero[i] - y[i])
    return ((2 * gradienteW)/ len(y)), ((2 * gradienteB)/ len(y))



   def GradientDescent(gradienteW, gradienteB):
      self.__w = self.__w - (gradienteW * self.__alpha)
      self.__b = self.__b - (gradienteB * self.__alpha)
      return self.__w, self.__b



   def Entrenamiento(X, y):
    for i in range self.__epochs.
     y_sombrero = ForwardP(X)
     gradienteW, gradienteB = CálculoGradientes(y, y_sombrero, X)
     GradientDescent(gradienteW, gradienteB)
    



   def Prediccion(X):
    return ForwardP(X, self.__w, self.__b)
     
