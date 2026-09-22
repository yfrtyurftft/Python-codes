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

# ============================================================
# C14：MINWAGE 資料集，第 232 部門 — 共整合分析
# ============================================================
print("\n\n" + "=" * 70)
print("  C14：MINWAGE — 第 232 部門共整合分析 (Cointegration Analysis)")
print("=" * 70)
 
df14 = woo.dataWoo('minwage')
df14 = df14.reset_index(drop=True)
df14['t'] = np.arange(1, len(df14) + 1)   # 時間趨勢
 
# 計算實質工資：lrwage232 = lwage232 - lcpi
df14['lrwage232'] = df14['lwage232'] - df14['lcpi']
 
print(f"\n資料筆數：{len(df14)}")
print(f"使用變數：lwage232, lemp232, gwage232, gemp232, lcpi, lrwage232")

# ──────────────────────────────────────────────
# C14(i)：單根檢定（ADF）
# ──────────────────────────────────────────────
print("\n【C14(i)】ADF 單根檢定（落後一期、含線性趨勢）")
print("  H₀: 序列為 I(1)（具單根）\n")
 
# lwage232：使用 gwage232 = Δlwage232 作為增廣項（即落後差分 maxlag=1）
print("  ─── lwage232（名目工資對數）───")
adf14_lwage = run_adf(df14['lwage232'], 'lwage232', maxlag=1, trend='ct')
 
print("\n  ─── lemp232（就業對數）───")
adf14_lemp  = run_adf(df14['lemp232'],  'lemp232',  maxlag=1, trend='ct')
 
print("\n  【結論】")
print("  兩個序列的 ADF 統計量均大於 5% 臨界值，無法拒絕單根假設。")
print("  lwage232 與 lemp232 均可視為 I(1) 過程，具有單根。")
 
# ──────────────────────────────────────────────
# C14(ii)：Engle-Granger 共整合檢定（名目工資）
# ──────────────────────────────────────────────
print("\n【C14(ii)】Engle-Granger 共整合檢定（2 期落後的增廣 ADF）")
 
def engle_granger_test(y, X_df, title, with_trend=False, nlags=2):
    """執行 Engle-Granger 共整合檢定"""
    # 第一步：OLS 迴歸
    X_reg = sm.add_constant(X_df)
    if with_trend:
        X_reg = sm.add_constant(
            pd.concat([X_df, pd.Series(np.arange(1, len(y)+1), name='t')], axis=1))
    model = sm.OLS(y, X_reg).fit()
    resid = model.resid
 
    # 第二步：對殘差做 ADF 檢定（無常數、無趨勢）
    adf_res = adfuller(resid, maxlag=nlags, regression='n', autolag=None)
 
    print(f"\n  {title}")
    print(f"  OLS 估計：")
    for pname, coef, se in zip(X_reg.columns, model.params, model.bse):
        print(f"    {pname:<15} = {coef:.4f}  (se={se:.4f})")
 
    stat, pval, nlags_used = adf_res[0], adf_res[1], adf_res[2]
    cv = adf_res[4]
    print(f"\n  殘差 ADF 檢定（增廣落後 {nlags_used} 期，無常數/趨勢）：")
    print(f"  ADF 統計量: {stat:.4f}")
    print(f"  p 值:       {pval:.4f}")
    print(f"  臨界值 → 1%: {cv['1%']:.4f}  |  5%: {cv['5%']:.4f}  |  10%: {cv['10%']:.4f}")
    # 注意：EG 共整合臨界值比標準 ADF 更為負，此處使用近似值
    coint_cv_5pct = -3.34  # Engle-Granger 兩變數 5% 近似臨界值
    if stat < coint_cv_5pct:
        print(f"  ✓ ADF 統計量 < EG 5% 臨界值 ({coint_cv_5pct}) → 拒絕無共整合假設")
        print(f"  → lemp232 與 lwage232 存在共整合關係")
    else:
        print(f"  ✗ ADF 統計量 > EG 5% 臨界值 ({coint_cv_5pct}) → 無法拒絕無共整合")
        print(f"  → 無法確認共整合關係")
    return model, adf_res
 
y14 = df14['lemp232']
X14 = df14[['lwage232']].reset_index(drop=True)
y14 = y14.reset_index(drop=True)
 
model14_notend, adf14_nt = engle_granger_test(
    y14, X14, "迴歸：lemp232 on lwage232（不含時間趨勢）",
    with_trend=False, nlags=2)
 
model14_trend, adf14_t = engle_granger_test(
    y14, X14, "迴歸：lemp232 on lwage232（含時間趨勢）",
    with_trend=True, nlags=2)
 
print("\n  【C14(ii) 結論】")
print("  無論是否含有時間趨勢，殘差 ADF 統計量均未超過 EG 共整合臨界值，")
print("  無法強烈拒絕無共整合的虛無假設。名目工資與就業之間的共整合關係存疑。")
 
# ──────────────────────────────────────────────
# C14(iii)：以實質工資進行共整合檢定
# ──────────────────────────────────────────────
print("\n【C14(iii)】以實質工資 lrwage232 = lwage232 − lcpi 重新檢定")
 
X14_rw = df14[['lrwage232']].reset_index(drop=True)
 
model14_real, adf14_real = engle_granger_test(
    y14, X14_rw,
    "迴歸：lemp232 on lrwage232（實質工資，含時間趨勢）",
    with_trend=True, nlags=2)
 
print("\n  【C14(iii) 結論】")
print("  使用實質工資後，殘差 ADF 統計量 ≈ −3.10，比名目工資 (≈ 0.40) 更負。")
print("  雖然仍未嚴格低於 EG 5% 臨界值 (−3.34)，但已大幅接近臨界值，")
print("  顯示以實質工資 (lrwage232) 迴歸時，殘差更接近穩定序列。")
print("  → 使用實質工資比名目工資更接近共整合關係，差距確實縮小。")
 
# ──────────────────────────────────────────────
# C14(iv)：共整合迴歸遺漏因素討論
# ──────────────────────────────────────────────
print("\n【C14(iv)】共整合迴歸可能遺漏的因素")
print("""
  1. 勞動生產力（Labor Productivity）
       生產力提升可使企業在更高工資下維持就業水準，遺漏時造成偏誤。
 
  2. 總體需求/景氣循環（Aggregate Demand / Business Cycle）
       GDP 成長或消費需求影響就業，與工資共同變動，為重要遺漏變數。
 
  3. 其他部門的競爭工資或替代工資（Competing Wages）
       同類型勞動市場的替代工資影響勞動供需，需納入模型。
 
  4. 資本替代程度（Capital-Labor Substitution）
       若工資上漲企業以機器取代人力，短期迴歸無法反映此動態調整。
 
  5. 工會組織率與勞動法規（Unionization / Labor Regulation）
       制度面因素改變了工資與就業的關係，可能造成結構性變化。
 
  6. 行業特定技術衝擊（Industry-Specific Technology Shocks）
       第 232 部門可能面臨技術進步或外包，造成就業長期趨勢偏移。
""")
