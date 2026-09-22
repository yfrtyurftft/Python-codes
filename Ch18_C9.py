import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
import wooldridge as woo
import warnings
warnings.filterwarnings('ignore')
 
 
# ============================================================
# 工具函數 (Helper Functions)
# ============================================================
 
def print_ols_table(model, title, param_labels=None):
    """以標準形式印出 OLS 估計結果"""
    print(f"\n{title}")
    print("─" * 70)
    if param_labels is None:
        param_labels = model.params.index.tolist()
    print(f"{'變數':<20} {'係數':>12} {'標準誤':>12} {'t 統計量':>10} {'p 值':>8}  顯著")
    print("─" * 70)
    for name, coef, se, t, p in zip(param_labels,
                                     model.params.values,
                                     model.bse.values,
                                     model.tvalues.values,
                                     model.pvalues.values):
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        print(f"{name:<20} {coef:>12.4f} {se:>12.4f} {t:>10.4f} {p:>8.4f}  {sig}")
    print("─" * 70)
    n     = int(model.nobs)
    r2    = model.rsquared
    adjr2 = model.rsquared_adj
    ser   = np.sqrt(model.mse_resid)
    print(f"R² = {r2:.4f}  |  Adj-R² = {adjr2:.4f}  |  SER = {ser:.4f}  |  N = {n}")
    print("*** p<0.01  ** p<0.05  * p<0.1")
 
 
def run_adf(series, name, maxlag=1, trend='ct'):
    """
    執行 ADF 單根檢定，並印出結果。
    trend: 'ct'=常數+趨勢, 'c'=僅常數, 'nc'=無常數與趨勢
    """
    trend_label = {'ct': '常數 + 線性趨勢', 'c': '僅常數', 'nc': '無常數/趨勢'}
    result = adfuller(series.dropna(), maxlag=maxlag, regression=trend, autolag=None)
    stat, pval, nlags, _, cv = result[0], result[1], result[2], result[3], result[4]
    print(f"\n  ADF 檢定: {name}")
    print(f"  趨勢項設定: {trend_label.get(trend, trend)}  |  落後期數: {nlags}")
    print(f"  H₀: 存在單根 (I(1) 序列)")
    print(f"  ADF 統計量:  {stat:.4f}")
    print(f"  p 值:        {pval:.4f}")
    print(f"  臨界值 → 1%: {cv['1%']:.4f}  |  5%: {cv['5%']:.4f}  |  10%: {cv['10%']:.4f}")
    if stat < cv['5%']:
        print(f"  ✓ 在 5% 顯著水準下拒絕 H₀ → {name} 可能為 I(0) (穩定)")
    else:
        print(f"  ✗ 無法拒絕 H₀ → {name} 可能具有單根 (I(1))")
    return result
 
 
def cochrane_orcutt(y, X, max_iter=100, tol=1e-8):
    """
    迭代 Cochrane-Orcutt 估計法
    ---
    流程：
      1. OLS 取得殘差
      2. 以 ê_t 對 ê_{t-1} 迴歸估計 ρ
      3. 準差分轉換 (刪去第一期)
      4. 重複直到 ρ 收斂
    """
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    model = sm.OLS(y_arr, X_arr).fit()
    rho = 0.0
 
    for i in range(max_iter):
        rho_prev = rho
        resid    = model.resid
        rho      = sm.OLS(resid[1:], resid[:-1]).fit().params[0]
        # CO 轉換：刪去第一期
        y_co = y_arr[1:] - rho * y_arr[:-1]
        X_co = X_arr[1:] - rho * X_arr[:-1]
        model = sm.OLS(y_co, X_co).fit()
        if abs(rho - rho_prev) < tol:
            print(f"  Cochrane-Orcutt 迭代收斂 (第 {i+1} 次迭代)")
            break
    return model, rho
 
 
def prais_winsten(y, X, max_iter=100, tol=1e-8):
    """
    迭代 Prais-Winsten 估計法
    ---
    與 CO 的差異：保留第一期觀測值，乘以 √(1−ρ²) 做轉換
    """
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    n     = len(y_arr)
    model = sm.OLS(y_arr, X_arr).fit()
    rho   = 0.0
 
    for i in range(max_iter):
        rho_prev = rho
        resid    = model.resid
        rho      = sm.OLS(resid[1:], resid[:-1]).fit().params[0]
        factor   = np.sqrt(1.0 - rho**2)
        # PW 轉換：第一期 × factor，其餘期準差分
        y_pw = np.concatenate([[factor * y_arr[0]],
                                y_arr[1:] - rho * y_arr[:-1]])
        X_pw = np.vstack([factor * X_arr[0],
                          X_arr[1:] - rho * X_arr[:-1]])
        model = sm.OLS(y_pw, X_pw).fit()
        if abs(rho - rho_prev) < tol:
            print(f"  Prais-Winsten 迭代收斂 (第 {i+1} 次迭代)")
            break
    return model, rho
 
 
# ============================================================
# C9：CONSUMP 資料集 — 實質人均可支配所得 AR 模型
# ============================================================
print("\n" + "=" * 70)
print("  C9：CONSUMP — 實質人均可支配所得自我迴歸模型")
print("=" * 70)
 
df9 = woo.dataWoo('consump')
df9 = df9.sort_values('year').reset_index(drop=True)
 
# 因變數：rdisp = real per capita disposable income (1992年美元)
# 時間趨勢 t：以 1959 年為第 1 期
df9['t']     = df9['year'] - df9['year'].min() + 1
df9['y_lag'] = df9['y'].shift(1)          # y_{t-1}
 
# ──────────────────────────────────────────────
# C9(i)：以 1989 年以前資料估計模型  y_t = α + βt + ρy_{t-1} + u_t
# ──────────────────────────────────────────────
print("\n【C9(i)】使用 1989 年以前資料估計 y_t = α + βt + ρy_{t-1} + u_t")
 
train = df9[(df9['year'] <= 1989) & df9['y_lag'].notna()].copy()
y_tr  = train['y']
X_tr  = sm.add_constant(train[['t', 'y_lag']])
 
model9 = sm.OLS(y_tr, X_tr).fit()
print_ols_table(model9, "OLS 估計結果（訓練資料：1960–1989）",
                param_labels=['α (常數)', 'β (時間趨勢 t)', 'ρ (y_{t-1})'])
 
alpha_hat = model9.params['const']
beta_hat  = model9.params['t']
rho_hat   = model9.params['y_lag']
print(f"\n估計模型：ŷ_t = {alpha_hat:.4f} + {beta_hat:.4f}t + {rho_hat:.4f}·y_{{t-1}}")
print(f"(括號內為標準誤：({model9.bse['const']:.4f})  ({model9.bse['t']:.4f})  ({model9.bse['y_lag']:.4f}))")
 
# ──────────────────────────────────────────────
# C9(ii)：預測 1990 年 y，並計算預測誤差
# ──────────────────────────────────────────────
print("\n【C9(ii)】預測 1990 年 y")
 
t_1990       = df9.loc[df9['year'] == 1990, 't'].values[0]
y_1989_act   = df9.loc[df9['year'] == 1989, 'y'].values[0]
y_1990_act   = df9.loc[df9['year'] == 1990, 'y'].values[0]
y_1990_pred  = alpha_hat + beta_hat * t_1990 + rho_hat * y_1989_act
forecast_err = y_1990_act - y_1990_pred
 
print(f"  t 值 (1990 年) = {t_1990}")
print(f"  y_1989 (實際值) = {y_1989_act:.2f}")
print(f"  ŷ_1990 (預測值) = {y_1990_pred:.2f}")
print(f"  y_1990 (實際值) = {y_1990_act:.2f}")
print(f"  預測誤差 = y_1990 − ŷ_1990 = {forecast_err:.2f}")
print(f"\n  → 模型在 1990 年低估了 {forecast_err:.2f} 美元"
      if forecast_err > 0 else f"\n  → 模型在 1990 年高估了 {abs(forecast_err):.2f} 美元")
 
# ──────────────────────────────────────────────
# C9(iii)：計算 1990s 的一步預測 MAE（含 y_{t-1}）
# ──────────────────────────────────────────────
print("\n【C9(iii)】1990–1995 年一步前瞻預測 MAE（AR 模型，使用第(i)部分參數）")
 
rows = []
for yr in range(1990, 1996):  # CONSUMP 資料至 1995 年
    if yr not in df9['year'].values: continue
    t_val     = df9.loc[df9['year'] == yr, 't'].values[0]
    y_prev    = df9.loc[df9['year'] == yr - 1, 'y'].values[0]
    y_actual  = df9.loc[df9['year'] == yr, 'y'].values[0]
    y_pred    = alpha_hat + beta_hat * t_val + rho_hat * y_prev
    rows.append({'年份': yr, '實際值': y_actual, '預測值': y_pred,
                 '絕對誤差': abs(y_actual - y_pred)})
 
df_mae = pd.DataFrame(rows)
print("\n" + df_mae.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
mae_ar = df_mae['絕對誤差'].mean()
print(f"\n  MAE (AR 模型，含 y_{{t-1}}) = {mae_ar:.4f}")
 
# ──────────────────────────────────────────────
# C9(iv)：刪去 y_{t-1} 的 MAE 比較
# ──────────────────────────────────────────────
print("\n【C9(iv)】刪去 y_{t-1} 後的 MAE 比較")
 
# 重新估計不含落後項的模型
X_tr_nlag  = sm.add_constant(train[['t']])
model9_nlag = sm.OLS(y_tr, X_tr_nlag).fit()
a2 = model9_nlag.params['const']
b2 = model9_nlag.params['t']
print(f"\n  不含 y_{{t-1}} 的模型：ŷ_t = {a2:.4f} + {b2:.4f}·t")
print(f"  (標準誤：({model9_nlag.bse['const']:.4f})  ({model9_nlag.bse['t']:.4f}))")
 
rows2 = []
for _, row in df_mae.iterrows():
    yr     = int(row['年份'])
    t_val  = df9.loc[df9['year'] == yr, 't'].values[0]
    y_pred = a2 + b2 * t_val
    rows2.append({'年份': yr, '實際值': row['實際值'], '預測值': y_pred,
                  '絕對誤差': abs(row['實際值'] - y_pred)})
 
df_mae2   = pd.DataFrame(rows2)
mae_nolag = df_mae2['絕對誤差'].mean()
print("\n" + df_mae2.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"\n  MAE 比較：")
print(f"    含 y_{{t-1}} (AR模型) : {mae_ar:.4f}")
print(f"    不含 y_{{t-1}}       : {mae_nolag:.4f}")
if mae_ar < mae_nolag:
    print(f"  → ★ AR 模型 MAE 較小，納入 y_{{t-1}} 預測效果較佳")
else:
    print(f"  → ★ 不含 y_{{t-1}} 的模型 MAE 較小，刪去落後項預測效果更好")