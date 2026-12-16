"""Reproduce the two plots from prespecified selections and bootstrap tables."""
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


INK, BLUE, TEAL, ORANGE, VIOLET = "#162c42", "#1266c5", "#14847b", "#bb560d", "#8a648b"
mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":INK,
                     "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":"#b9c9d4", "axes.axisbelow":True, "grid.color":"#dfebf1",
                     "xtick.major.size":0, "ytick.major.size":0, "axes.titlecolor":INK})


def amplitude(root):
    with (root/"estimates.tsv").open() as f:
        rows = {(r["group"], r["metric"]):[float(r[k]) for k in ("value","low95","high95")]
                for r in csv.DictReader(f, delimiter="\t")
                if r["section"]=="peaks" and r["model"]=="fm" and r["metric"].startswith("range_")}
    fig, ax = plt.subplots(figsize=(9.4,5.1))
    fig.subplots_adjust(left=.16,right=.97,bottom=.18,top=.75)
    fig.text(.038,.92,"Quanto movimento ricostruisce WearUsFM?",size=18,weight="bold")
    fig.text(.038,.86,"Escursione angolare media per giunto in blocchi da 900 ms con almeno 10° di moto.",size=10.7)
    spec = [("range_y","Reale",INK), ("range_free","FM, estremi liberi",TEAL),
            ("range_sync","FM, agli istanti degli estremi reali",BLUE)]
    for j,(key,label,color) in enumerate(spec):
        for i,g in enumerate(["main","fast","slow"]):
            v,l,h=rows[g,key]
            y=2-i+.23*(1-j)
            ax.barh(y,v,color=color,height=.178)
            ax.plot([l,h],[y,y],color="#75828c",lw=1.5)
            ax.plot([l,h],[y,y],"|",color="#75828c",ms=6)
            ax.text(h+.6,y,f"{v:.1f}°".replace(".",","),va="center",weight="bold",color=color,size=10)
    fig.legend(handles=[Patch(color=c,label=t) for _,t,c in spec],loc="center left",
               bbox_to_anchor=(.026,.79),frameon=False,ncol=3,fontsize=10.2,handlelength=1.2)
    ax.set_yticks([2,1,0],["Tutti","Rapidi","Lenti"],fontweight="bold")
    ax.grid(axis="x")
    ax.set_xlim(0,53)
    ax.set_xticks(np.arange(0,51,10),[f"{i}°" for i in range(0,51,10)])
    fig.text(.038,.036,"Barre sottili = IC 95% fra utenti. Rapidi = variazione di almeno 15° in 100 ms.",size=9.6)
    fig.savefig(root/"escursione.png",dpi=165)
    plt.close(fig)


def traces(root, cache):
    picks = json.loads((root/"traces.json").read_text())
    rows = (("matched","Avvio abbinato"),("missed","Avvio reale senza abbinamento"),
            ("false","Avvio stimato senza abbinamento"))
    labels = {"MCP":"base", "PIP":"intermedia", "DIP":"distale"}
    fingers = dict(INDEX="indice",RING="anulare",PINKY="mignolo",THUMB="pollice",MIDDLE="medio")
    models = [("y","Angolo reale", INK,2.4),("fm","WearUsFM",BLUE,2.45),
              ("raw","TEMPONet",ORANGE,1.35),("ema","TEMPONet EMA",VIOLET,1.45)]
    fig, axes=plt.subplots(3,1,figsize=(10,8.8))
    fig.subplots_adjust(left=.095,right=.96,top=.815,bottom=.12,hspace=.61)
    fig.text(.035,.946,"Quando il movimento comincia",size=19,weight="bold")
    fig.text(.035,.908,"Tre utenti diversi. Le finestre sono scelte per hash entro ciascun esito del rilevatore.",size=10.8)
    fig.legend(handles=[Line2D([0],[0],label=l,color=c,lw=w,ls="--" if m=="ema" else "-")
                        for m,l,c,w in models],loc="center left",bbox_to_anchor=(.025,.865),frameon=False,ncol=4,fontsize=10.8)
    with np.load(cache,allow_pickle=False) as z:
        for ax,(kind,title) in zip(axes,rows):
            info = picks[kind]
            t,tp = info["true_patch"], info["pred_patch"]
            zero = t if t>=0 else tp
            x = (np.arange(160)-zero)*25
            use = (x>=-400)&(x<=500)&(np.arange(160)>=6)&(np.arange(160)<154)
            finger,joint,axis = info["key"].split("|")[-2].split("_")
            what = "flesso-estensione" if axis=="FE" else "movimento laterale"
            desc = f"{what}, {fingers[finger]} ({labels.get(joint,joint)})"
            if kind=="matched":
                title += f"  ·  {(tp-t)*25:+d} ms"
            ax.set_title(title,loc="left",weight="bold",pad=9,fontsize=12)
            ax.set_title(desc,loc="right",fontsize=10,pad=9)
            ax.grid(axis="y")
            for m,_,color,lw in models[::-1]:
                v=z[kind+"_"+m]
                ax.plot(x[use], v[use], color=color, lw=lw, ls="--" if m=="ema" else "-")
                event = t if m=="y" else tp if m=="fm" else -1
                if event>=0:
                    ax.axvline(x[event],color=color,lw=1,ls=":",alpha=.82)
                    ax.scatter([x[event]],[v[event]],s=64,color=color,edgecolor="white",lw=1.15,zorder=6)
            ax.set_xlim(-400,500)
            ax.set_xticks(np.arange(-400,501,100))
            ax.set_ylabel("Angolo (°)",fontsize=10)
    fig.text(.52,.066,"Tempo rispetto all’avvio evidenziato (ms)",ha="center",size=10.8)
    fig.text(.035,.018,"Punti = avvii cinematici rilevati su riferimento e FM. Scale verticali diverse. Le tracce illustrano singoli casi.",size=9.6)
    fig.savefig(root/"traiettorie.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    amplitude(Path(sys.argv[1]))
    traces(Path(sys.argv[1]), Path(sys.argv[2]))
