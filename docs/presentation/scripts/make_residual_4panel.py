"""잔차와 편상관 4패널 그림 (MIT chg_hi 실데이터, 실제 단위).

(a) A vs SOH, (b) A vs B, (c) A vs C: 각각 A로 그은 회귀선과 예시 세그먼트 하나의 예측/실제/잔차.
(d) x = SOH 잔차, y = B 잔차와 C 잔차 (각 변수의 표준편차로 나눈 단위) -> 기울기 = 편상관 크기 비교.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
for f in ("malgun.ttf", "malgunbd.ttf"):
    font_manager.fontManager.addfont(rf"C:\Windows\Fonts\{f}")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "savefig.dpi": 220})
INK, SUB, GREY = "#1F2A36", "#5A6570", "#9AA3AD"
COL_A, COL_B, COL_C, COL_Y = "#3A4049", "#C7701E", "#1F5F99", "#2E7D4F"

d = np.load(HERE / "chg_hi_example.npz", allow_pickle=True)
A = d["stat_v_std_raw"] * 1000          # mV
B = d["stat_v_iqr_raw"] * 1000          # mV
C = d["stat_v_med_raw"]                 # V
Y = d["soh"].astype(float)
n = len(Y)


def fit(x, v):
    b1, b0 = np.polyfit(x, v, 1)
    return b0, b1


fits = {k: fit(A, v) for k, v in (("Y", Y), ("B", B), ("C", C))}
pred = {k: fits[k][0] + fits[k][1] * A for k in fits}
res = {"Y": Y - pred["Y"], "B": B - pred["B"], "C": C - pred["C"]}
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
pcB, pcC = r(res["B"], res["Y"]), r(res["C"], res["Y"])
rAy, rAB, rAC = r(A, Y), r(A, B), r(A, C)
print(f"rAy {rAy:.3f} rAB {rAB:.3f} rAC {rAC:.3f} | partial B {pcB:+.4f} C {pcC:+.4f}")

# 예시 세그먼트: A가 중간 범위, SOH 잔차 ~ +1sd, C 잔차 ~ -1sd, B 잔차 작음
sd = {k: res[k].std() for k in res}
zA = (A - np.median(A)) / A.std()
score = ((res["Y"] / sd["Y"] - 1.0) ** 2 + (res["C"] / sd["C"] + 1.0) ** 2 + (res["B"] / sd["B"]) ** 2 * 0.5
         + zA ** 2 * 0.5)
i0 = int(np.argmin(score))
ex = {k: dict(pred=float(pred[k][i0]), act=float({"Y": Y, "B": B, "C": C}[k][i0]), res=float(res[k][i0])) for k in res}
print("example idx", i0, "cell", d["cell"][i0], "cycle", d["cycle"][i0], "A", round(A[i0], 2), ex)

rng = np.random.default_rng(5)
idx = rng.choice(n, 3000, replace=False)
lim = lambda v: np.percentile(v, [0.5, 99.5])

fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.2))
fig.subplots_adjust(left=0.07, right=0.98, top=0.855, bottom=0.07, wspace=0.26, hspace=0.42)


def base(ax, v, col, k, ylab, unit_fmt, title, sub):
    ax.scatter(A[idx], v[idx], s=7, color=col, alpha=0.22, lw=0, zorder=1)
    xl = lim(A); yl = lim(v)
    pad = (yl[1] - yl[0]) * 0.06
    ax.set_xlim(*xl); ax.set_ylim(yl[0] - pad, yl[1] + pad)
    t = np.array(xl)
    ax.plot(t, fits[k][0] + fits[k][1] * t, color=COL_A, lw=2.2, zorder=2, label="A로 예측한 선")
    e = ex[k]
    ax.plot([A[i0]] * 2, [e["pred"], e["act"]], color=col, lw=2.4, ls=(0, (3, 2)), zorder=3)
    ax.scatter([A[i0]], [e["pred"]], s=55, facecolor="white", edgecolor=COL_A, lw=1.8, zorder=4)
    ax.scatter([A[i0]], [e["act"]], s=85, color=col, edgecolor="white", lw=1.2, zorder=5, marker="o")
    txt = (f"예시 세그먼트\n예측  {unit_fmt(e['pred'])}\n실제  {unit_fmt(e['act'])}\n"
           f"잔차  {'+' if e['res'] >= 0 else '-'}{unit_fmt(abs(e['res']), resid=True)}")
    ax.text(0.97, 0.04 if k != "C" else 0.96, txt, transform=ax.transAxes, ha="right",
            va="bottom" if k != "C" else "top", fontsize=10, color=INK, linespacing=1.45, family="Malgun Gothic",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=col, lw=1.2))
    ax.set_xlabel("A = stat_v_std  (구간 전압 표준편차, mV)")
    ax.set_ylabel(ylab)
    ax.set_title(f"{title}\n{sub}", loc="left", fontsize=12, color=INK, linespacing=1.5)
    ax.grid(color="#E9EDF1", lw=0.6, zorder=0)


base(axes[0, 0], Y, COL_Y, "Y", "SOH",
     lambda v, resid=False: f"{v:.3f}", "(a) A로 SOH를 예측", rf"$r_{{Ay}}$ = {rAy:+.2f}.  남은 세로 거리가 SOH 잔차")
RES_LIM = 3.2


def resid_panel(ax, v, col, k, nm, raw_fmt, title, rxa):
    """x = A, y = A로 설명하고 남은 값(원래 변수의 표준편차로 나눈 단위). 0선 = A로 예측한 값."""
    z = res[k] / v.std()
    sdz = z.std()
    ax.axhspan(-sdz, sdz, color=col, alpha=0.10, zorder=0)
    ax.scatter(A[idx], z[idx], s=7, color=col, alpha=0.22, lw=0, zorder=1)
    xl = lim(A)
    ax.set_xlim(*xl); ax.set_ylim(-RES_LIM, RES_LIM)
    ax.axhline(0, color=COL_A, lw=2.2, zorder=2)
    ax.text(xl[0] + 0.01 * (xl[1] - xl[0]), 0.08, "0 = A로 예측한 값", fontsize=9.5, color=COL_A, va="bottom")
    e = ex[k]
    ze = e["res"] / v.std()
    ax.plot([A[i0]] * 2, [0, ze], color=col, lw=2.4, ls=(0, (3, 2)), zorder=3)
    ax.scatter([A[i0]], [0], s=55, facecolor="white", edgecolor=COL_A, lw=1.8, zorder=4)
    ax.scatter([A[i0]], [ze], s=85, color=col, edgecolor="white", lw=1.2, zorder=5)
    ax.text(0.97, 0.04, f"예시 세그먼트\n잔차  {raw_fmt(e['res'])}\n= 표준화 {ze:+.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10, color=INK, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=col, lw=1.2))
    ax.text(0.97, 0.96, f"잔차 분산 {1 - rxa ** 2:.0%}\n(음영 = 잔차 ±1 표준편차)", transform=ax.transAxes, ha="right",
            va="top", fontsize=10, color=col, fontweight="bold", linespacing=1.4)
    ax.set_xlabel("A = stat_v_std  (구간 전압 표준편차, mV)")
    ax.set_ylabel(f"{nm} 잔차  (A로 설명하고 남은 값, 표준화 단위)")
    ax.set_title(title, loc="left", fontsize=12, color=INK, linespacing=1.5)
    ax.grid(color="#E9EDF1", lw=0.6, zorder=0)


resid_panel(axes[0, 1], B, COL_B, "B", "B", lambda v: f"{v:+.1f} mV",
            f"(b) A로 설명하고 남은 B  (B = stat_v_iqr)\n$r_{{AB}}$ = {rAB:+.2f}.  잔차 분산 1 - $r_{{AB}}^2$ = {1 - rAB ** 2:.0%}, A와 겹치지 않는 변동이 적다", rAB)
resid_panel(axes[1, 0], C, COL_C, "C", "C", lambda v: f"{v * 1000:+.1f} mV",
            f"(c) A로 설명하고 남은 C  (C = stat_v_med)\n$r_{{AC}}$ = {rAC:+.2f}.  잔차 분산 1 - $r_{{AC}}^2$ = {1 - rAC ** 2:.0%}, A와 겹치지 않는 변동이 많다", rAC)

# (d) 잔차끼리
ax = axes[1, 1]
# 잔차 자체의 표준편차로 나눔 -> 회귀 기울기 = 잔차끼리의 상관(편상관), SOH 자신은 기울기 1
zy = res["Y"] / res["Y"].std()
zB, zC = res["B"] / res["B"].std(), res["C"] / res["C"].std()
ax.scatter(zy[idx], zB[idx], s=7, color=COL_B, alpha=0.22, lw=0, zorder=1)
ax.scatter(zy[idx], zC[idx], s=7, color=COL_C, alpha=0.22, lw=0, zorder=1)
t = np.array([-2.6, 2.6])
for z, col, pc, nm in ((zB, COL_B, pcB, "B"), (zC, COL_C, pcC, "C")):
    b1 = np.polyfit(zy, z, 1)[0]
    ax.plot(t, b1 * t, color=col, lw=2.6, zorder=3)
ax.axhline(0, color=GREY, lw=0.8, zorder=0); ax.axvline(0, color=GREY, lw=0.8, zorder=0)
ax.plot(t, t, color=COL_Y, lw=2.4, ls=(0, (5, 3)), zorder=4)
ax.text(2.0, 2.85, "SOH 잔차 자신 (기울기 1)", ha="right", va="top", fontsize=10.5, color=COL_Y,
        fontweight="bold", linespacing=1.35)
ax.scatter([zy[i0]], [zy[i0]], s=80, color=COL_Y, edgecolor="white", lw=1.2, zorder=6)
ax.scatter([zy[i0]], [zB[i0]], s=70, color=COL_B, edgecolor="white", lw=1.2, zorder=5)
ax.scatter([zy[i0]], [zC[i0]], s=85, color=COL_C, edgecolor="white", lw=1.2, zorder=5)
ax.annotate("예시 세그먼트", (zy[i0], zC[i0]), (zy[i0] + 0.35, zC[i0] - 0.75), fontsize=9.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.set_xlim(-2.6, 2.6); ax.set_ylim(-3.0, 3.0)
ax.text(0.03, 0.96, f"C 잔차   편상관 {pcC:+.2f}\n기울기 -0.40: SOH 잔차와 반대로 함께 움직임 → 추가", transform=ax.transAxes, va="top",
        fontsize=10.5, color=COL_C, fontweight="bold", linespacing=1.4)
ax.text(0.97, 0.04, f"B 잔차   편상관 {pcB:+.2f}\n기울기 거의 0 → 탈락", transform=ax.transAxes, va="bottom",
        ha="right", fontsize=10.5, color=COL_B, fontweight="bold", linespacing=1.4)
ax.set_xlabel("SOH 잔차  (A로 설명하고 남은 SOH, 잔차 표준편차 단위)")
ax.set_ylabel("SOH, B, C 잔차  (A로 설명하고 남은 값, 잔차 표준편차 단위)")
ax.set_title("(d) 잔차끼리 비교 = 편상관\nSOH 잔차 기준선(기울기 1)에 비해 B, C 잔차의 기울기 = 편상관", loc="left", fontsize=12,
             color=INK, linespacing=1.5)
ax.grid(color="#E9EDF1", lw=0.6, zorder=0)
ax.set_aspect("auto")

fig.text(0.07, 0.965, "잔차 = 실제 값 - A로 예측한 값,  편상관 = 잔차끼리의 상관", fontsize=17, fontweight="bold",
         color=INK)
fig.text(0.07, 0.932, f"MIT 충전 끝 구간(chg_hi), 학습 셀 73개 세그먼트 {n:,}개.  A = stat_v_std,  B = stat_v_iqr,  "
         "C = stat_v_med.  점은 무작위 3,000개, 선과 상관은 전체 데이터.", fontsize=10.5, color=SUB)
fig.text(0.07, 0.012, f"예시 세그먼트: {d['cell'][i0]} 셀, {d['cycle'][i0]} 사이클 (A = {A[i0]:.1f} mV).  "
         "(d)의 잔차는 각 잔차의 표준편차로 나눠 한 축에 놓았다. 그래서 선의 기울기가 곧 상관이다.", fontsize=9.5, color=SUB)
out = HERE.parent / "figures" / "S05_residual_partial_4panel.png"
fig.savefig(out, facecolor="white")
print("saved", out)
