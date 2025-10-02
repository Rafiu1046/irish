from sklearn.datasets import load_iris      

iris_dataset = load_iris()
print(iris_dataset.keys())

print(iris_dataset['data'])

print(iris_dataset['target'])
print(iris_dataset['target_names'])
print(iris_dataset['feature_names'])

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    iris_dataset['data'], iris_dataset['target'], random_state=0)



print("X_train shape: {}".format(X_train.shape))
print("y_train shape: {}".format(y_train.shape))

print("X_test shape: {}".format(X_test.shape))
print("y_test shape: {}".format(y_test.shape))

import pandas as pd
import mglearn 
from pandas.plotting import scatter_matrix

import pandas as pd
import mglearn
from sklearn.datasets import load_iris
from pandas.plotting import scatter_matrix

import pandas as pd
import mglearn
from sklearn.datasets import load_iris
from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt



# put data into a pandas dataframe
iris_dataframe = pd.DataFrame(iris_dataset['data'],
  columns=iris_dataset['feature_names'])

# make a scatter matrix from the dataframe, colored by y_train
grr = scatter_matrix(iris_dataframe, c=iris_dataset['target'],
figsize=(15, 15), marker='o',
hist_kwds={'bins': 20}, s=60, alpha=.8,
cmap=mglearn.cm3)
plt.show()

