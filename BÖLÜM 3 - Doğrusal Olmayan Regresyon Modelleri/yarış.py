import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from sklearn import model_selection
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import scale, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn import neighbors
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR


df = pd.read_csv(r"C:\Users\Yusuf Soylu\Desktop\Makine Öğrenmesi\BÖLÜM 3 - Doğrusal Olmayan Regresyon Modelleri\Hitters.csv")
df = df.dropna()
dms = pd.get_dummies(df[["League", "Division", "NewLeague"]])
y = df["Salary"]
# Çünkü Salary hedef değişken, diğer üçü zaten dummy’ye dönüştürüldü.
x_ = df.drop(["Salary", "League", "Division", "NewLeague"], axis = 1).astype("float64") 
# Bu sayede dummy tuzağı (multicollinearity) engelleniyor.
x = pd.concat([x_, dms[["League_N", "Division_W", "NewLeague_N"]]], axis = 1) 

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 42)
     
rf_model = RandomForestRegressor(random_state = 42).fit(x_train, y_train)

rf_params = {"max_depth" :[5, 8, 10], 
             "max_features" : [2, 5, 10],
             "n_estimators" : [200, 500, 1000, 2000],
             "min_samples_split" : [2,10,80,100]}

rf_cv_model = GridSearchCV(rf_model, rf_params, cv = 10, n_jobs = -1, verbose = 2).fit(x_train,y_train)

print(rf_cv_model.best_params_)