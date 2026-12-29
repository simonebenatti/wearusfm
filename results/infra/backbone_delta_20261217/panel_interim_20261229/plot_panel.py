"""Plot the complete trajectory from the aggregate JSON (no per-user data)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "panel.json").read_text())["train_student_panel"]
x = [d["step"] for d in data]
c0, delta = [[d[arm]["mae_deg"] for d in data] for arm in ("C0", "DELTA")]
diff = [b - a for a, b in zip(c0, delta)]
ink, grey, ref, residual = "#172E42", "#526779", "#B6541D", "#007576"
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.85), gridspec_kw={"height_ratios": [1.9, 1]})
fig.subplots_adjust(left=.10, right=.965, bottom=.136, top=.806, hspace=.51)
fig.text(.065, .924, "Errore angolare durante il training", fontsize=18, color=ink, weight="bold")
fig.text(.066, .872, "32 utenti di training  ·  256 finestre fisse  ·  Studente con maschere  ·  Misure ogni 500 passi",
         size=10.6, color=grey)
for ax in (a, b):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E9EB", linewidth=.85)
    ax.set_xlim(-310, 19850)
    ax.tick_params(length=0, pad=7, colors=grey, labelsize=10)
    ax.set_xticks([0, 5000, 10000, 15000, 19500])
a.set_xticklabels([])
a.set_ylim(15.45,20.36)
a.set_yticks(range(16,21))
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}°"))
for values, color, label in ((c0, ref, "C0   Riferimento"), (delta, residual, "DELTA   Residuale")):
    a.plot(x, values, lw=2, marker="o", ms=3, color=color, label=label)
a.legend(loc="upper right", ncol=2, frameon=False, labelcolor="linecolor", fontsize=10.5)
b.text(0, 1.14, "Differenza DELTA − C0", transform=b.transAxes, fontsize=11.5, color=ink, weight="bold")
b.text(1, 1.14, "Sotto zero la residuale ha meno errore", ha="right", transform=b.transAxes, fontsize=10.5, color=grey)
b.axhline(0, color=grey, lw=.9)
b.bar(x, diff, width=335, color=[residual if d <= 0 else ref for d in diff])
b.set_ylim(-.48,.745)
b.set_yticks([-.3, 0, .3, .6])
b.yaxis.set_major_formatter(FuncFormatter(lambda v,_: (f"{v:+.1f}°" if v else "0°").replace(".",",").replace("-","−")))
b.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:,.0f}".replace(",",".")))
b.set_xlabel("Passi di training", fontsize=10.5, color=grey, labelpad=8)
fig.savefig(HERE / "panel.png", dpi=160, facecolor="white")
