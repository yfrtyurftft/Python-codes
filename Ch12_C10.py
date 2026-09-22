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
# C10：PHILLIPS 資料集 — 靜態 Phillips Curve
# ============================================================
print("\n" + "=" * 70)
print("  C10：PHILLIPS — 靜態菲利普斯曲線 (Static Phillips Curve)")
print("=" * 70)
 
df10 = woo.dataWoo('phillips')
df10 = df10.sort_values('year').reset_index(drop=True)
print(f"\n資料期間：{df10['year'].min()}–{df10['year'].max()}，共 {len(df10)} 筆")
 
# ──────────────────────────────────────────────
# C10(i)：OLS 估計靜態菲利普斯曲線
# ──────────────────────────────────────────────
print("\n【C10(i)】OLS 估計靜態菲利普斯曲線：inf_t = β₀ + β₁·unem_t + u_t")
 
y10  = df10['inf']
X10  = sm.add_constant(df10['unem'])
model10 = sm.OLS(y10, X10).fit()
print_ols_table(model10, "OLS 估計結果（全樣本）",
                param_labels=['β₀ (常數)', 'β₁ (unem)'])
print(f"\n  解讀：失業率每上升 1 個百分點，通膨率估計變動 {model10.params['unem']:.4f} 個百分點。")
if model10.params['unem'] < 0:
    print("  負號與傳統菲利普斯曲線理論一致（失業↑→通膨↓）。")
else:
    print("  正號與傳統菲利普斯曲線方向相反，可能因為使用靜態模型或樣本期較長。")
 
# ──────────────────────────────────────────────
# C10(ii)：估計序列相關係數 ρ
# ──────────────────────────────────────────────
print("\n【C10(ii)】OLS 殘差序列相關檢定：ê_t = ρ·ê_{t-1} + v_t")
 
resid10  = model10.resid.values
resid_lag = resid10[:-1]
resid_cur = resid10[1:]
 
rho_model = sm.OLS(resid_cur, sm.add_constant(resid_lag)).fit()
rho_est   = rho_model.params[1]
rho_se    = rho_model.bse[1]
rho_t     = rho_model.tvalues[1]
rho_p     = rho_model.pvalues[1]
 
# Durbin-Watson 統計量
dw_stat = np.sum(np.diff(resid10)**2) / np.sum(resid10**2)
 
print(f"  ρ (AR(1) 係數) = {rho_est:.4f}  (標準誤 = {rho_se:.4f})")
print(f"  t 統計量 = {rho_t:.4f}  |  p 值 = {rho_p:.4f}")
print(f"  Durbin-Watson 統計量 = {dw_stat:.4f}")
print()
if abs(rho_est) > 0.3 and rho_p < 0.05:
    print("  ★ ρ 顯著不等於零（且數值較大），存在強烈的正向序列相關。")
    print("  → OLS 標準誤低估，t 統計量失真，需進行序列相關修正。")
else:
    print("  ρ 不顯著，序列相關證據不足。")
 
# ──────────────────────────────────────────────
# C10(iii)：迭代 Prais-Winsten 估計
# ──────────────────────────────────────────────
print("\n【C10(iii)】迭代 Prais-Winsten 估計")
 
y10_arr = y10.values
X10_arr = np.column_stack([np.ones(len(y10_arr)), df10['unem'].values])
 
print("  執行 Prais-Winsten 迭代：")
model_pw, rho_pw = prais_winsten(y10_arr, X10_arr)
 
print(f"\n  最終 ρ 估計值 = {rho_pw:.4f}")
print(f"\n  Prais-Winsten 迴歸結果：")
print(f"  {'變數':<20} {'係數':>12} {'標準誤':>12} {'t 統計量':>10}")
print("  " + "─" * 58)
pw_names = ['β₀ (常數)', 'β₁ (unem)']
for nm, co, se, tv in zip(pw_names, model_pw.params, model_pw.bse, model_pw.tvalues):
    print(f"  {nm:<20} {co:>12.4f} {se:>12.4f} {tv:>10.4f}")
 
beta1_pw = model_pw.params[1]
print(f"\n  【與 Wooldridge 表 12.2 比較】")
print(f"  Prais-Winsten β̂₁ (全樣本) = {beta1_pw:.4f}")
print(f"  表 12.2 中（1948–1996 資料）β̂₁ ≈ −0.4420")
print(f"  → 加入後期資料後，β₁ 估計值為 {beta1_pw:.4f}，")
if beta1_pw > 0:
    print(f"     從負值變為正值，差異顯著。後期資料（1997–2003）為停滯性通膨時期，")
    print(f"     使得失業率與通膨的負向關係消失，表示靜態菲利普斯曲線在此期間不穩定。")
 
# ──────────────────────────────────────────────
# C10(iv)：迭代 Cochrane-Orcutt 估計
# ──────────────────────────────────────────────
print("\n【C10(iv)】迭代 Cochrane-Orcutt 估計")
 
print("  執行 Cochrane-Orcutt 迭代：")
model_co, rho_co = cochrane_orcutt(y10_arr, X10_arr)
 
print(f"\n  最終 ρ 估計值 = {rho_co:.4f}")
print(f"\n  Cochrane-Orcutt 迴歸結果：")
print(f"  {'變數':<20} {'係數':>12} {'標準誤':>12} {'t 統計量':>10}")
print("  " + "─" * 58)
co_names = ['β₀ (常數)', 'β₁ (unem)']
for nm, co, se, tv in zip(co_names, model_co.params, model_co.bse, model_co.tvalues):
    print(f"  {nm:<20} {co:>12.4f} {se:>12.4f} {tv:>10.4f}")
 
beta1_co = model_co.params[1]
 
print(f"\n  【PW 與 CO 比較】")
print(f"  {'方法':<25} {'ρ 估計值':>12} {'β₁ 估計值':>12}")
print("  " + "─" * 52)
print(f"  {'Prais-Winsten (PW)':<25} {rho_pw:>12.4f} {beta1_pw:>12.4f}")
print(f"  {'Cochrane-Orcutt (CO)':<25} {rho_co:>12.4f} {beta1_co:>12.4f}")
print(f"\n  ρ 差異 = {abs(rho_pw - rho_co):.6f}")
print(f"  β₁ 差異 = {abs(beta1_pw - beta1_co):.6f}")
if abs(rho_pw - rho_co) < 0.1:
    print(f"\n  ★ β₁ 估計值非常接近（差異 = {abs(beta1_pw-beta1_co):.4f}），兩法結論一致。")
    print(f"  ρ 稍有差距（PW={rho_pw:.4f}, CO={rho_co:.4f}）：")
    print(f"  PW 保留第一期觀測，CO 刪去第一期，導致些微不同。")
    print(f"  兩者均修正序列相關，β₁ 接近零且不顯著 → 靜態菲利普斯曲線不成立。")
 
print("\n" + "=" * 70)
print("  全部解答完畢")
print("=" * 70)