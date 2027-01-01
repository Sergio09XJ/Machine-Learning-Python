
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