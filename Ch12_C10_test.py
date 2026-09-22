# Ch12 C10 (Python version)

import numpy as np
import statsmodels.api as sm
from wooldridge import data
from statsmodels.regression.linear_model import GLSAR

# 讀取資料
phillips = data('phillips')

inf = phillips['inf'].values
unem = phillips['unem'].values

Y = inf
X = sm.add_constant(unem)

#(i) OLS regression
model_ols = sm.OLS(Y, X).fit()
print(model_ols.summary())

#(ii) Residual AR(1) (estimate rho)
uhat = model_ols.resid

uhat_lag = np.roll(uhat, 1)
uhat_lag[0] = np.nan  # 第一筆沒有 lag

mask = ~np.isnan(uhat_lag)

model_rho = sm.OLS(uhat[mask], uhat_lag[mask]).fit()

print(model_rho.summary())

rho_ols = model_rho.params[0]
print("Estimated rho from OLS residuals:", rho_ols)

#(iii) PW iteration
model_pw = GLSAR(Y, X, rho=1)

res_pw = model_pw.iterative_fit(maxiter=50)

print(res_pw.summary())

# AR(1) parameter
rho_pw = model_pw.rho
print("PW rho:", rho_pw)

#(iv) CO iteration
y_co = Y[1:]
X_co = X[1:]

model_co = GLSAR(y_co, X_co, rho=1)
res_co = model_co.iterative_fit(maxiter=50)

print(res_co.summary())