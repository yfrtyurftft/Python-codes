import pandas as pd
import numpy as np
import statsmodels.api as sm
from wooldridge import data

consump = data("consump")
print(consump)
consump["y_lag"] = consump["y"].shift(1)
consump["t"] = np.arange(1, len(consump) + 1)

#(i)
train = consump[consump["year"] <= 1989].dropna()
X_train = train[["t", "y_lag"]]
X_train = sm.add_constant(X_train)
y_train = train["y"]
model = sm.OLS(y_train, X_train).fit()
print(model.summary())

#(ii)
data1990 = consump[consump["year"] == 1990]

X_1990 = data1990[["t", "y_lag"]]
X_1990 = sm.add_constant(X_1990)

yhat_1990 = model.predict(X_1990)

error_1990 = data1990["y"].values - yhat_1990.values

print(yhat_1990, error_1990)

#(iii)
test_years = range(1990, 2000)

errors = []

for yr in test_years:

    temp = consump[consump["year"] == yr]

    X = temp[["t", "y_lag"]]
    X = sm.add_constant(X)

    yhat = model.predict(X)

    err = temp["y"].values - yhat.values

    errors.append(err[0])

MAE_iii = np.mean(np.abs(errors))
print(MAE_iii)

#(iv)
X_train_iv = train[["t"]]
X_train_iv = sm.add_constant(X_train_iv)
model_iv = sm.OLS(y_train, X_train_iv).fit()

errors_iv = []

for yr in test_years:

    temp = consump[consump["year"] == yr]

    X = temp[["t"]]
    X = sm.add_constant(X)

    yhat = model_iv.predict(X)

    err = temp["y"].values - yhat.values

    errors_iv.append(err[0])

MAE_iv = np.mean(np.abs(errors_iv))
print(MAE_iv)