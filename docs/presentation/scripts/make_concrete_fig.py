"""S08 고도화: Bernoulli -> Binary Concrete -> HardConcrete 구성 과정 (2행 x 4열 흐름도).

수식은 model_lib/models/hard_concrete.py와 동일:
  u ~ U(0,1), L = log u - log(1-u)          (u는 표본을 뽑는 난수 재료, 게이트 분포가 아님)
  Bernoulli       g = 1[log a + L > 0]                     -> P(g=1) = sigmoid(log a)
  Binary Concrete g~ = sigmoid((log a + L) / beta)
  HardConcrete    g = clip(g~ (zeta - gamma) + gamma, 0, 1)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "figures"
for f in ("malgun.ttf", "malgunbd.ttf"):
    font_manager.fontManager.addfont(rf"C:\Windows\Fonts\{f}")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "savefig.dpi": 200})
INK, SUB, ACC, ACC2, GREY = "#1F2A36", "#5A6570", "#1F5F99", "#C7701E", "#B8BEC4"

sig = lambda t: 1 / (1 + np.exp(-t))
rng = np.random.default_rng(0)
U = rng.uniform(1e-8, 1 - 1e-8, 400_000)
L = np.log(U) - np.log(1 - U)
LA, BETA, GAM, ZETA = 0.5, 2 / 3, -0.1, 1.1
x = LA + L
gt = sig(x / BETA)
sbar = gt * (ZETA - GAM) + GAM
gh = np.clip(sbar, 0, 1)
p_bern = sig(LA)
p0, p1 = (gh == 0).mean(), (gh == 1).mean()

fig = plt.figure(figsize=(17, 8.4))
gs = fig.add_gridspec(2, 4, left=0.045, right=0.962, top=0.80, bottom=0.085, wspace=0.5, hspace=0.95)
ax = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)]


def title(a, head, formula, color=INK):
    a.set_title(f"{head}\n{formula}", loc="left", fontsize=11.5, color=color, linespacing=1.5)


def arrow(a, b):
    pa, pb = a.get_position(), b.get_position()
    y = 0.5 * (pa.y0 + pa.y1)
    fig.patches.append(FancyArrowPatch((pa.x1 + 0.008, y), (pb.x0 - 0.036, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=16, lw=1.6, color=SUB))


def group(axes, text, color):
    p0_, p1_ = axes[0].get_position(), axes[-1].get_position()
    y = p0_.y1 + 0.085
    fig.lines.append(plt.Line2D([p0_.x0 - 0.02, p1_.x1], [y - 0.008] * 2, transform=fig.transFigure, color=color, lw=2))
    fig.text(p0_.x0 - 0.02, y, text, fontsize=13, fontweight="bold", color=color, va="bottom")


xs = np.linspace(-8, 8, 600)
dens_x = sig(xs - LA) * (1 - sig(xs - LA))

# ── 1행: Bernoulli를 "난수 + 계단"으로 뽑는 법 ──────────────────────────────
a = ax[0][0]
a.hist(U, bins=40, range=(0, 1), density=True, color=GREY)
a.set_ylim(0, 1.9); a.set_xlabel("u"); a.set_ylabel("밀도")
a.text(0.5, 1.45, "표본을 뽑는 재료일 뿐,\n게이트의 분포가 아님", ha="center", va="center", fontsize=10, color=SUB,
       bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREY, lw=0.8))
title(a, "① 재료: 표준 난수 u", r"$u \sim \mathrm{Uniform}(0,1)$  (학습 안 함)", SUB)

a = ax[0][1]
a.plot(xs, dens_x, color=INK, lw=1.8)
a.fill_between(xs, dens_x, where=xs > 0, color=ACC2, alpha=0.35)
a.fill_between(xs, dens_x, where=xs <= 0, color=GREY, alpha=0.35)
a.axvline(0, color=SUB, lw=0.8, ls=":")
a.annotate("", (LA, 0.262), (0, 0.262), arrowprops=dict(arrowstyle="->", color=ACC, lw=1.4))
a.text(LA + 0.3, 0.262, "log α만큼 이동", color=ACC, fontsize=9.5, va="center")
a.text(2.4, 0.15, f"0보다 큰 넓이\n= {p_bern:.2f}", color=ACC2, fontsize=10)
a.set_xlabel(r"$\log\alpha + L$"); a.set_xlim(-8, 8); a.set_ylim(0, 0.29); a.set_ylabel("밀도")
title(a, "② 로지스틱 잡음으로 바꾸고 학습값 log α를 더함", r"$L = \log u - \log(1-u)$")

a = ax[0][2]
a.step([-8, 0, 8], [0, 1, 1], where="post", color=ACC2, lw=2.4)
a.set_xlim(-8, 8); a.set_ylim(-0.08, 1.12); a.set_yticks([0, 1])
a.set_xlabel(r"$\log\alpha + L$"); a.set_ylabel("g")
title(a, "③ 0보다 크면 1 (계단 함수)", r"$g = \mathbb{1}[\log\alpha + L > 0]$", ACC2)

a = ax[0][3]
a.bar([0, 1], [1 - p_bern, p_bern], width=0.14, color=ACC2)
for k, v in enumerate([1 - p_bern, p_bern]):
    a.text(k, v + 0.03, f"{v:.2f}", ha="center", fontsize=10, color=ACC2)
a.set_xlim(-0.3, 1.3); a.set_ylim(0, 1); a.set_xticks([0, 1]); a.set_xlabel("g"); a.set_ylabel("확률")
title(a, "④ 게이트 분포: log α가 정한 Bernoulli", r"$P(g=1) = \sigma(\log\alpha)$", ACC2)

# ── 2행: 계단을 시그모이드로 (Binary Concrete) -> 늘리고 자르기 (HardConcrete) ───
a = ax[1][0]
for b, c, ls, lw in ((2.0, GREY, "-", 1.4), (BETA, ACC, "-", 2.4), (0.2, INK, "--", 1.4)):
    a.plot(xs, sig(xs / b), color=c, lw=lw, ls=ls, label=f"β = {b:.2g}")
a.step([-8, 0, 8], [0, 1, 1], where="post", color=ACC2, lw=1.2, alpha=0.7, label="③의 계단 (β→0)")
a.set_xlim(-8, 8); a.set_xlabel(r"$\log\alpha + L$"); a.set_ylabel(r"$\tilde g$")
a.legend(fontsize=8.5, frameon=False, loc="lower right")
title(a, "⑤ ③의 계단을 온도 β의 시그모이드로", r"$\tilde g = \sigma((\log\alpha + L)/\beta)$", ACC)

a = ax[1][1]
a.hist(gt, bins=50, range=(0, 1), density=True, color=ACC, alpha=0.85)
a.set_xlabel(r"$\tilde g$"); a.set_ylabel("밀도")
a.text(0.5, 0.9, "미분 가능하지만\n정확히 0은 나오지 않음", transform=a.transAxes, ha="center", va="top",
       fontsize=10, color=INK)
title(a, "⑥ Binary Concrete (β = 2/3)", r"값은 $(0,1)$ 안의 연속값", ACC)

a = ax[1][2]
h, e = np.histogram(sbar, bins=60, range=(GAM, ZETA), density=True)
cen = 0.5 * (e[1:] + e[:-1])
col = np.where((cen < 0) | (cen > 1), ACC2, ACC)
a.bar(e[:-1], h, width=np.diff(e), align="edge", color=col, alpha=0.85)
for v in (0, 1):
    a.axvline(v, color=SUB, lw=0.9, ls=":")
a.text(0.06, 1.5, r"← $P(\bar s<0)$ = " + f"{p0:.2f}", color=ACC2, fontsize=9.5, ha="left")
a.text(0.94, 1.32, r"$P(\bar s>1)$ = " + f"{p1:.2f} →", color=ACC2, fontsize=9.5, ha="right")
a.set_xlim(-0.2, 1.2); a.set_ylim(0, 1.7); a.set_xlabel(r"$\bar s$"); a.set_ylabel("밀도")
title(a, f"⑦ (0,1)을 (γ, ζ) = ({GAM}, {ZETA})로 늘림", r"$\bar s = \tilde g\,(\zeta-\gamma) + \gamma$")

a = ax[1][3]
mid = gh[(gh > 0) & (gh < 1)]
cnt, e = np.histogram(mid, bins=40, range=(0, 1))
a.bar(e[:-1], cnt / len(gh) / np.diff(e), width=np.diff(e), align="edge", color=ACC, alpha=0.85)
a2 = a.twinx(); a2.spines["right"].set_visible(True)
a2.bar([0, 1], [p0, p1], width=0.035, color=ACC2); a2.set_ylim(0, 1)
a2.annotate(f"P(g=0) = {p0:.2f}", (0, p0), (0.05, 0.78), fontsize=9.5, color=ACC2,
            arrowprops=dict(arrowstyle="-", color=ACC2, lw=0.8))
a2.annotate(f"P(g=1) = {p1:.2f}", (1, p1), (0.95, 0.9), fontsize=9.5, color=ACC2, ha="right",
            arrowprops=dict(arrowstyle="-", color=ACC2, lw=0.8))
a.set_ylim(0, 2.6)
a2.set_ylabel("점질량 (주황)", color=ACC2, fontsize=9.5); a2.tick_params(labelsize=9)
a.set_xlabel("g"); a.set_ylabel("밀도 (파랑)")
title(a, "⑧ 0과 1로 잘라 HardConcrete 완성", r"$g = \min(1, \max(0, \bar s))$, 정확한 0 생김")

# ── 화살표, 그룹 머리말, 제목 ──────────────────────────────────────────────
for r in range(2):
    for k in range(3):
        arrow(ax[r][k], ax[r][k + 1])
group(ax[0], "Bernoulli: 난수 + 계단으로 뽑기", ACC2)
group(ax[1][:2], "Binary Concrete: 계단 → 시그모이드", ACC)
group(ax[1][2:], "HardConcrete: 늘리고 자르기", INK)
fig.text(0.012, 0.965, "게이트 분포를 정하는 것은 학습되는 log α 하나이고, 난수 u는 표본을 뽑는 재료일 뿐이다",
         fontsize=15, fontweight="bold", color=INK)
fig.text(0.012, 0.93, "1행은 Bernoulli 게이트를 난수로 뽑는 방법. 2행은 ③의 계단만 시그모이드로 바꾸고(⑤), "
         "그 결과를 늘린 뒤 잘라(⑦, ⑧) HardConcrete를 만든다.", fontsize=11, color=SUB)
fig.text(0.5, 0.012, f"log α = {LA}, β = 2/3, γ = -0.1, ζ = 1.1 (Louizos 2018 기본값, model_lib/models/hard_concrete.py와 동일). "
         "표본 40만 개 시뮬레이션.", ha="center", fontsize=9.5, color=SUB)

out = OUT / "S08_concrete_construction.png"
fig.savefig(out, facecolor="white")
print("saved", out, "| p_bern", round(p_bern, 3), "p0", round(p0, 3), "p1", round(p1, 3))
