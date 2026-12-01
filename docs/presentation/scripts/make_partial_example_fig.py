"""편상관 그룹 확장 예시 그림 (가상 숫자).

상관 구조를 정확히 갖는 표본을 만든다: r_Ay = 0.90, r_By = 0.85, r_Cy = 0.40, r_AB = 0.95, r_AC = 0.10.
그 표본에서 산점도, A를 뺀 잔차 산점도, 편상관 분해, 채택 결정, 2단계 이후 절차를 한 장에 그린다.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT = Path(__file__).resolve().parent.parent / "figures"
for f in ("malgun.ttf", "malgunbd.ttf"):
    font_manager.fontManager.addfont(rf"C:\Windows\Fonts\{f}")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 10, "savefig.dpi": 200})
INK, SUB, GREY, LINE = "#1F2A36", "#5A6570", "#B8BEC4", "#D9DDE2"
COL_A, COL_B, COL_C = "#3B3F46", "#C7701E", "#1F5F99"
BG_B, BG_C = "#FBF1E6", "#E9F0F7"

# ── 정확한 상관 구조를 갖는 표본 ─────────────────────────────────────────────
R_AY, R_BY, R_CY, R_AB, R_AC = 0.90, 0.85, 0.40, 0.95, 0.10
names = ["y", "A", "B", "C"]


def corr_matrix(r_bc):
    return np.array([[1, R_AY, R_BY, R_CY],
                     [R_AY, 1, R_AB, R_AC],
                     [R_BY, R_AB, 1, r_bc],
                     [R_CY, R_AC, r_bc, 1]])


cands = [r for r in np.linspace(-0.5, 0.6, 1101) if np.linalg.eigvalsh(corr_matrix(r)).min() > 1e-3]
R_BC = min(cands, key=lambda r: abs(r - 0.15))
Rm = corr_matrix(R_BC)
rng = np.random.default_rng(7)
n = 260
Z = rng.standard_normal((n, 4))
Z -= Z.mean(0)
Z = Z @ np.linalg.inv(np.linalg.cholesky(np.cov(Z, rowvar=False)).T)       # 표본 공분산 = I
X = Z @ np.linalg.cholesky(Rm).T                                            # 표본 상관 = Rm (정확히)
y, A, B, C = X.T
emp = np.corrcoef(X, rowvar=False)
assert np.allclose(emp, Rm, atol=1e-10)


def resid(v, z):
    M = np.column_stack([z, np.ones(len(v))])
    return v - M @ np.linalg.lstsq(M, v, rcond=None)[0]


ey = resid(y, A)
eB, eC = resid(B, A), resid(C, A)
pc = {"B": np.corrcoef(eB, ey)[0, 1], "C": np.corrcoef(eC, ey)[0, 1]}
formula = {k: (r_xy - r_xa * R_AY) / np.sqrt((1 - r_xa ** 2) * (1 - R_AY ** 2))
           for k, r_xy, r_xa in (("B", R_BY, R_AB), ("C", R_CY, R_AC))}
for k in pc:
    assert abs(pc[k] - formula[k]) < 1e-9
print("r_BC", round(R_BC, 3), "| partial", {k: round(v, 4) for k, v in pc.items()})

# ── 배치 ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12.6))
W = [1.12, 1, 1, 1.08, 1.32, 1.1]
gs = fig.add_gridspec(2, 6, left=0.04, right=0.985, top=0.825, bottom=0.375, wspace=0.42, hspace=0.95,
                      width_ratios=W)
sgA = gs[:, 0].subgridspec(2, 1, height_ratios=[1.35, 1], hspace=0.62)
axA, axA2 = fig.add_subplot(sgA[0]), fig.add_subplot(sgA[1])
rows = {"B": [fig.add_subplot(gs[0, c]) for c in range(1, 5)],
        "C": [fig.add_subplot(gs[1, c]) for c in range(1, 5)]}
axD = fig.add_subplot(gs[:, 5])
axS = fig.add_axes([0.04, 0.035, 0.945, 0.255])


def ttl(a, head, sub=None, color=INK):
    a.set_title(head if sub is None else f"{head}\n{sub}", loc="left", fontsize=11.2, color=color,
                linespacing=1.45)


def fit_line(a, x, v, color, lim=3.2):
    b = np.polyfit(x, v, 1)
    t = np.array([-lim, lim])
    a.plot(t, b[0] * t + b[1], color=color, lw=1.8, zorder=3)


def scatter(a, x, v, color, lim=3.2):
    a.scatter(x, v, s=9, color=color, alpha=0.45, lw=0, zorder=2)
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal", adjustable="box")
    a.axhline(0, color=LINE, lw=0.6, zorder=1); a.axvline(0, color=LINE, lw=0.6, zorder=1)
    a.set_xticks([-2, 0, 2]); a.set_yticks([-2, 0, 2])


def rbadge(a, text, color, loc=(0.04, 0.95)):
    a.text(*loc, text, transform=a.transAxes, fontsize=10.5, color="white", fontweight="bold", va="top",
           bbox=dict(boxstyle="round,pad=0.3", fc=color, ec="none"), zorder=6)


# ── 0열: 시드 A ──────────────────────────────────────────────────────────────
scatter(axA, A, y, COL_A); fit_line(axA, A, y, COL_A)
axA.set_xlabel("A (표준화)"); axA.set_ylabel("SOH (표준화)")
rbadge(axA, r"$r_{Ay}$ = 0.90", COL_A)
ttl(axA, "출발: 그룹 = {A}", "시드 A가 통제 변수 z가 됨")

axA2.barh([0], [R_AY ** 2], color=COL_A, height=0.5)
axA2.barh([0], [1 - R_AY ** 2], left=[R_AY ** 2], color="#E8D9C6", height=0.5, hatch="///", ec="#C9A27A", lw=0)
axA2.text(R_AY ** 2 / 2, 0, "A가 설명\n81%", color="white", ha="center", va="center", fontsize=10, fontweight="bold")
axA2.text(R_AY ** 2 + (1 - R_AY ** 2) / 2, 0, "19%", color="#8A5A2B", ha="center", va="center",
          fontsize=10, fontweight="bold")
axA2.annotate("A가 모르는 SOH 변동\n= 후보가 채워야 할 몫", (0.905, -0.27), (0.42, -0.95), fontsize=9.6,
              color="#8A5A2B", ha="center", arrowprops=dict(arrowstyle="->", color="#8A5A2B", lw=1))
axA2.set_xlim(0, 1); axA2.set_ylim(-1.25, 0.5); axA2.axis("off")
ttl(axA2, "SOH 분산의 분해", r"$r_{Ay}^2 = 0.81$,  $1 - r_{Ay}^2 = 0.19$")

# ── 후보 행 ──────────────────────────────────────────────────────────────────
spec = {
    "B": dict(x=B, e=eB, r_xy=R_BY, r_xa=R_AB, col=COL_B, bg=BG_B,
              head="후보 B: SOH와 많이 닮았지만, A와도 거의 같은 정보",
              resid_note="B는 거의 남지 않음 → 무관"),
    "C": dict(x=C, e=eC, r_xy=R_CY, r_xa=R_AC, col=COL_C, bg=BG_C,
              head="후보 C: SOH와 덜 닮았지만, A가 모르는 정보를 가짐",
              resid_note="C는 남고, SOH와 함께 움직임"),
}
for k, s in spec.items():
    a1, a2, a3, a4 = rows[k]
    col = s["col"]
    # 행 배경과 머리말
    p1, p4 = a1.get_position(), a4.get_position()
    fig.patches.append(FancyBboxPatch((p1.x0 - 0.03, p1.y0 - 0.05), p4.x1 - p1.x0 + 0.04, p1.height + 0.128,
                                      boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                      fc=s["bg"], ec="none", zorder=-10))
    fig.text(p1.x0 - 0.022, p1.y1 + 0.06, s["head"], fontsize=12.5, fontweight="bold", color=col)

    # ① x vs SOH
    scatter(a1, s["x"], y, col); fit_line(a1, s["x"], y, col)
    a1.set_xlabel(f"{k} (표준화)"); a1.set_ylabel("SOH")
    rbadge(a1, rf"$r_{{{k}y}}$ = {s['r_xy']:.2f}", col)
    ttl(a1, "① 단순 상관: SOH와 얼마나 닮았나")

    # ② x vs A
    scatter(a2, A, s["x"], GREY); fit_line(a2, A, s["x"], COL_A)
    a2.set_xlabel("A"); a2.set_ylabel(k)
    rbadge(a2, rf"$r_{{{k}A}}$ = {s['r_xa']:.2f}", COL_A)
    a2.text(0.96, 0.05, f"A와 겹치는 몫 {s['r_xa'] ** 2 * 100:.1f}%", transform=a2.transAxes, ha="right",
            fontsize=9.2, color=SUB)
    ttl(a2, "② A와 얼마나 겹치나")

    # ③ 잔차 vs 잔차
    scatter(a3, s["e"], ey, col); fit_line(a3, s["e"], ey, col)
    a3.set_xlabel(rf"$e_{k}$ = {k} - (A로 예측한 {k})")
    a3.set_ylabel(r"$e_{SOH}$ = SOH - (A로 예측)")
    rbadge(a3, rf"편상관 = {pc[k]:+.2f}", col)
    sd = s["e"].std()
    a3.axvspan(-sd, sd, color=col, alpha=0.08, zorder=0)
    a3.text(0.96, 0.05, f"{k}에 남은 분산 {(1 - s['r_xa'] ** 2) * 100:.1f}%", transform=a3.transAxes,
            ha="right", fontsize=9.2, color=SUB)
    ttl(a3, "③ A를 뺀 나머지끼리의 상관", s["resid_note"], )

    # ④ 분해: 전체 연관 - A 경유 연관 = 분자
    via = s["r_xa"] * R_AY
    num = s["r_xy"] - via
    den = np.sqrt((1 - s["r_xa"] ** 2) * (1 - R_AY ** 2))
    ys = [3.6, 2.6, 1.6]
    vals = [s["r_xy"], via, num]
    labs = [rf"전체 연관  $r_{{{k}y}}$", rf"A 경유  $r_{{{k}A}} r_{{Ay}}$", "고유 연관 (분자)"]
    cols = [GREY, COL_A, col]
    for yy, v, lb, c in zip(ys, vals, labs, cols):
        a4.barh(yy, v, height=0.62, color=c, alpha=0.9 if c != GREY else 1)
        a4.text(-0.03, yy, lb, ha="right", va="center", fontsize=9.6, color=INK)
        a4.text(max(v, 0) + 0.025, yy, f"{v:+.3f}" if c == col else f"{v:.3f}", va="center", fontsize=9.8,
                color=c if c != GREY else SUB, fontweight="bold" if c == col else None)
    a4.axvline(0, color=SUB, lw=0.8)
    a4.text(0.5, 0.62, rf"분모 $\sqrt{{(1-r_{{{k}A}}^2)(1-r_{{Ay}}^2)}}$ = {den:.3f}", ha="center", fontsize=9.8,
            color=INK, transform=a4.get_xaxis_transform() if False else a4.transData)
    a4.text(0.5, 0.0, f"편상관 = {num:+.3f} / {den:.3f} = {num / den:+.2f}", ha="center", fontsize=11.2,
            color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.2))
    a4.set_xlim(0, 1.0); a4.set_ylim(-0.45, 4.15)
    a4.set_yticks([]); a4.set_xticks([0, 0.5, 1]); a4.spines["left"].set_visible(False)
    ttl(a4, "④ 분자 = 전체 연관 - A 경유 연관")

# 시드 -> 각 행 화살표
pa = axA.get_position()
for k in ("B", "C"):
    pb = rows[k][0].get_position()
    fig.patches.append(FancyArrowPatch((pa.x1 + 0.004, 0.5 * (pa.y0 + pa.y1)),
                                       (pb.x0 - 0.034, 0.5 * (pb.y0 + pb.y1)), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=15, lw=1.4, color=SUB,
                                       connectionstyle="arc3,rad=0.0"))

# ── 결정 패널 ────────────────────────────────────────────────────────────────
xb = np.array([0, 1])
w = 0.36
simple = [R_BY, R_CY]
part = [abs(pc["B"]), abs(pc["C"])]
axD.bar(xb - w / 2, simple, w, color=GREY)
axD.bar(xb + w / 2, part, w, color=[COL_B, COL_C])
for i in range(2):
    axD.text(xb[i] - w / 2, simple[i] / 2, "단순 상관", rotation=90, ha="center", va="center", fontsize=10,
             color=INK)
axD.text(xb[1] + w / 2, part[1] / 2, "편상관 (A 통제)", rotation=90, ha="center", va="center", fontsize=10,
         color="white", fontweight="bold")
axD.text(xb[0] + w / 2, part[0] + 0.075, "편상관", ha="center", fontsize=9.5, color=COL_B)
for i in range(2):
    axD.text(xb[i] - w / 2, simple[i] + 0.02, f"{simple[i]:.2f}", ha="center", fontsize=10, color=SUB)
    axD.text(xb[i] + w / 2, part[i] + 0.02, f"{part[i]:.2f}", ha="center", fontsize=10.5, fontweight="bold",
             color=[COL_B, COL_C][i])
axD.axhline(0.02, color="#B3261E", lw=1.1, ls="--")
axD.text(1.4, 0.04, "문턱\n0.02", color="#B3261E", fontsize=9, ha="left", va="bottom")
axD.set_xticks(xb); axD.set_xticklabels(["후보 B", "후보 C"], fontsize=11)
axD.set_ylim(0, 1.18); axD.set_xlim(-0.6, 1.65)
axD.set_ylabel("|상관계수|")
axD.annotate("단순 상관 기준이면\nB가 1등", (xb[0] - w / 2, R_BY), (-0.55, 1.03), fontsize=9.6, color=SUB,
             arrowprops=dict(arrowstyle="->", color=SUB, lw=0.9))
axD.annotate("편상관 기준이면\nC 채택, B 탈락", (xb[1] + w / 2 + 0.17, part[1] - 0.02), (0.55, 0.93), fontsize=10.2,
             color=COL_C, fontweight="bold", arrowprops=dict(arrowstyle="->", color=COL_C, lw=1.1))
ttl(axD, "⑤ 결정: |편상관|이 가장 크고", "문턱을 넘는 후보를 추가")
pD = axD.get_position()
for k in ("B", "C"):
    p4 = rows[k][3].get_position()
    fig.patches.append(FancyArrowPatch((p4.x1 + 0.006, 0.5 * (p4.y0 + p4.y1)), (pD.x0 - 0.03, 0.5 * (p4.y0 + p4.y1)),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=15, lw=1.4,
                                       color=SUB))

# ── 2단계 이후 절차 ──────────────────────────────────────────────────────────
axS.set_xlim(0, 100); axS.set_ylim(0, 10); axS.axis("off")
axS.add_patch(FancyBboxPatch((0, 0), 100, 10, boxstyle="round,pad=0,rounding_size=0.6", fc="#F4F5F7", ec="none",
                             zorder=-5))
axS.text(1.2, 9.25, "2단계 이후: 그룹 = {A, C}, 통제 변수가 여러 개면 잔차로 계산", fontsize=13, fontweight="bold",
         color=INK, va="top")


def box(x0, y0, w_, h_, text, fc="white", ec=INK, tc=INK, fs=10.5, bold=False):
    axS.add_patch(FancyBboxPatch((x0, y0), w_, h_, boxstyle="round,pad=0.25,rounding_size=0.5", fc=fc, ec=ec, lw=1.2))
    axS.text(x0 + w_ / 2, y0 + h_ / 2, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.4,
             fontweight="bold" if bold else None)


def arr(p, q, color=SUB, text=None, tpos=None):
    axS.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.3, color=color))
    if text:
        axS.text(*tpos, text, fontsize=10, color=color, ha="center", fontweight="bold")


box(1.5, 2.6, 11, 3.6, "그룹 {A, C}\n통제 변수 2개", fc="#E9F0F7", ec=COL_C, tc=COL_C, bold=True)
box(17, 4.9, 19, 2.5, "SOH를 A, C에 함께 회귀\n→ 잔차 $e_{SOH}$")
box(17, 1.2, 19, 2.5, "후보 D를 A, C에 함께 회귀\n→ 잔차 $e_D$")
box(41, 2.6, 13, 3.6, r"corr($e_{SOH}$, $e_D$)" + "\n= 편상관", fc="white", ec=COL_C, tc=COL_C, bold=True)
arr((13.4, 4.4), (16.6, 6.1)); arr((13.4, 4.4), (16.6, 2.5))
arr((36.4, 6.1), (40.6, 4.8)); arr((36.4, 2.5), (40.6, 4.0))
# 다이아몬드
cx, cy, hw, hh = 64.5, 4.4, 8.2, 3.6
axS.add_patch(Polygon([[cx - hw, cy], [cx, cy + hh], [cx + hw, cy], [cx, cy - hh]], closed=True, fc="white",
                      ec=INK, lw=1.2))
axS.text(cx, cy, "후보 중 |편상관| 최대값 ≥ 0.02\n그리고 그룹 크기 < 4 ?", ha="center", va="center", fontsize=9.8,
         color=INK, linespacing=1.4)
arr((54.4, 4.4), (cx - hw - 0.3, 4.4))
box(78, 5.6, 9.5, 2.3, "예: 그 후보를 추가\n{A, C, D}로 다시 반복", fc="#E9F0F7", ec=COL_C, tc=COL_C, fs=10)
box(78, 1.0, 9.5, 2.3, "아니오: 확장 멈춤", fc="#FBEAEA", ec="#B3261E", tc="#B3261E", fs=10)
arr((cx + hw * 0.55, cy + hh * 0.45), (77.6, 6.75), COL_C)
arr((cx + hw * 0.55, cy - hh * 0.45), (77.6, 2.15), "#B3261E")
axS.text(89.2, 4.4, "통제 변수가 1개면\n표의 공식과\n잔차 상관이 같은 값.\n2개 이상이면\n한꺼번에 회귀한\n잔차로 계산", fontsize=9.2,
         color=SUB, va="center", ha="left", linespacing=1.4)

# ── 제목 ─────────────────────────────────────────────────────────────────────
fig.text(0.04, 0.965, "편상관은 'SOH와 닮은 특징'이 아니라 '그룹이 아직 모르는 SOH 정보를 가진 특징'을 고른다",
         fontsize=17, fontweight="bold", color=INK)
fig.text(0.04, 0.932, "가상의 숫자 예시. 시드 A가 있는 그룹에 후보 B와 C 중 하나를 더한다. "
         "y = SOH, 문턱 0.02 (parameters.py의 FIXED_MIN_PARTIAL_CORR), 그룹 최대 크기 4.",
         fontsize=11.5, color=SUB)
fig.text(0.985, 0.006, f"표본 {n}개를 상관 구조가 정확히 맞도록 생성 (r_BC = {R_BC:.2f}). "
         "③의 잔차 상관과 ④의 공식 값이 일치함을 확인.", ha="right", fontsize=9, color=SUB)

out = OUT / "S05_partial_group_example.png"
fig.savefig(out, facecolor="white")
print("saved", out)
