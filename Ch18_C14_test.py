# ============================================
# Ch18 C14
# Python version
# ============================================

# 匯入需要的套件
import wooldridge as woo              # Wooldridge 教科書資料集
import pandas as pd                   # 資料處理
import statsmodels.api as sm          # OLS regression
from statsmodels.tsa.stattools import adfuller  # ADF test

# ============================================
# 載入資料
# ============================================

# 載入 minwage 資料
d = woo.data("minwage")

# 建立 time trend
# range(len(d)) 會產生 0,1,2,...
# +1 變成 1,2,3,...
d["t"] = range(1, len(d) + 1)

# ============================================
# (i) ADF test
# ============================================

# ---------- lwage232 ----------

# adfuller():
# regression="ct"
# c = constant
# t = trend
# 所以 ct = constant + trend

# maxlag=1 表示加入一階 augmentation lag
adf_lwage = adfuller(
    d["lwage232"],
    maxlag=1,
    regression="ct"
)

print("ADF test for lwage232")
print("ADF statistic:", adf_lwage[0])
print("p-value:", adf_lwage[1])
print("critical values:", adf_lwage[4])
print()


# ---------- lemp232 ----------

adf_lemp = adfuller(
    d["lemp232"],
    maxlag=1,
    regression="ct"
)

print("ADF test for lemp232")
print("ADF statistic:", adf_lemp[0])
print("p-value:", adf_lemp[1])
print("critical values:", adf_lemp[4])
print()

# ============================================
# (ii) Engle-Granger test
# ============================================

# ---------- with trend ----------

# 建立自變數矩陣
# sm.add_constant() 自動加入截距項
X1 = d[["lwage232", "t"]]
X1 = sm.add_constant(X1)

# OLS regression
coint1 = sm.OLS(d["lemp232"], X1).fit()

# 顯示 regression result
print(coint1.summary())

# residuals
# .resid 取得殘差
d["u1"] = coint1.resid

# residual ADF test
# regression="n"
# n = no constant, no trend
eg1 = adfuller(
    d["u1"],
    maxlag=2,
    regression="n"
)

print("Engle-Granger test (with trend)")
print("ADF statistic:", eg1[0])
print("p-value:", eg1[1])
print("critical values:", eg1[4])
print()


# ---------- without trend ----------

X2 = d[["lwage232"]]
X2 = sm.add_constant(X2)

coint2 = sm.OLS(d["lemp232"], X2).fit()

print(coint2.summary())

d["u2"] = coint2.resid

eg2 = adfuller(
    d["u2"],
    maxlag=2,
    regression="n"
)

print("Engle-Granger test (without trend)")
print("ADF statistic:", eg2[0])
print("p-value:", eg2[1])
print("critical values:", eg2[4])
print()

# ============================================
# (iii) Real wage cointegration
# ============================================

# real wage
# log(real wage) = log(nominal wage) - log(price)
d["lrwage"] = d["lwage232"] - d["lcpi"]

# regression with real wage
X3 = d[["lrwage", "t"]]
X3 = sm.add_constant(X3)

coint3 = sm.OLS(d["lemp232"], X3).fit()

print(coint3.summary())

# residuals
d["u3"] = coint3.resid

# residual ADF test
eg3 = adfuller(
    d["u3"],
    maxlag=2,
    regression="n"
)

print("Engle-Granger test (real wage)")
print("ADF statistic:", eg3[0])
print("p-value:", eg3[1])
print("critical values:", eg3[4])
print()