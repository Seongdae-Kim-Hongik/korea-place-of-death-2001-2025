"""Figures from the CSV files written by analysis.py.  Usage: python figures.py results figures"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R, F = Path(sys.argv[1]), Path(sys.argv[2]); F.mkdir(exist_ok=True)
C = {"hosp": "#0072B2", "home": "#D55E00", "nurs": "#009E73", "other": "#999999"}
L = {"hosp": "Medical institution", "home": "Home", "nurs": "Social welfare facility", "other": "Other or unknown"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("pdf", "tiff"):
        fig.savefig(F / f"{name}.{ext}", dpi=600 if ext == "tiff" else 300, bbox_inches="tight",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Figure 1: monthly series
m = pd.read_csv(R / "monthly.csv")
d = pd.to_datetime(m.ym.astype(str), format="%Y%m")
m.loc[m.ym < 200401, "nurs"] = float("nan")
fig, ax = plt.subplots(figsize=(7.0, 3.9))
for k, style in [("hosp", "-"), ("home", "-"), ("nurs", "-")]:
    ax.plot(d, m[k], style, color=C[k], lw=1.3, label=L[k])
for ym, lab in [("2008-07", "A"), ("2018-02", "B"), ("2020-03", "C"), ("2023-05", "D")]:
    ax.axvline(pd.Timestamp(ym), color="#555555", lw=0.8, ls="--")
    ax.text(pd.Timestamp(ym), 86, lab, ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(0, 85); ax.set_ylabel("Share of monthly deaths (%)"); ax.set_xlabel("Year")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
save(fig, "Figure_1")

# Figure 2: place of death by cause, 2001 and 2025
c = pd.read_csv(R / "cause_2001_2025.csv")
c["other"] = 100 - c.hospital - c.home - c.facility
c = c[c.cause != "COVID-19"].set_index(["cause", "yr"])
order = ["Neoplasms", "Respiratory", "Circulatory", "Dementia or neurological", "Other", "External", "Ill-defined"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, yr, letter in zip(axes, (2001, 2025), "AB"):
    left = pd.Series(0.0, index=order)
    for col, k in [("hospital", "hosp"), ("home", "home"), ("facility", "nurs"), ("other", "other")]:
        v = c.xs(yr, level="yr").loc[order, col]
        ax.barh(order, v, left=left, color=C[k], label=L[k], height=0.72)
        left += v
    ax.set_xlim(0, 100); ax.set_title(f"{letter}   {yr}", loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Share of deaths (%)")
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, -0.08), ncol=4, frameon=False)
fig.tight_layout(w_pad=1.8)
save(fig, "Figure_2")

# Figure 3: adjusted provincial odds ratios, 2018-2025
g = pd.read_csv(R / "logit.csv")
g = g[(g.era == "2018–2025") & (g.variable == "prov")]
order = g[g.site == "facility"].sort_values("or", ascending=False).level.tolist()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
for ax, site, letter, title, col in [(axes[0], "facility", "A", "Social welfare facility", C["nurs"]),
                                     (axes[1], "home", "B", "Home", C["home"])]:
    s = g[g.site == site].set_index("level").loc[order]
    y = range(len(order))
    ax.errorbar(s["or"], y, xerr=[s["or"] - s.lo, s.hi - s["or"]], fmt="o", ms=4, color=col, lw=1.2)
    ax.axvline(1, color="#555555", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.1, 2.2)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"]); ax.minorticks_off()
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("Adjusted odds ratio (Seoul = 1)")
axes[0].set_yticks(range(len(order)), order); axes[0].invert_yaxis()
fig.tight_layout(w_pad=1.8)
save(fig, "Figure_3")
