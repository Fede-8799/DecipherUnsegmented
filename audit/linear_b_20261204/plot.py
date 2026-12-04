"""Make the audit figures from the numeric tables, using Matplotlib's noninteractive backend."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
LABELS={"w000":"Gap 0,00","w025":"Gap 0,25","D":"Gap 0,50","w075":"Gap 0,75","A":"Gap 1,00","lag1":"Lag1"}
INK="#162c42"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9ca9b4",
                     "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
                     "figure.dpi":120,"savefig.dpi":170,"axes.grid":True,"grid.alpha":.23})


def grid(path,prob=False):
    d=pd.read_csv(ROOT/("checkpoints.csv" if prob else "metrics.csv"))
    fig,axes=plt.subplots(2,3,figsize=(12,6.8),sharex=True,sharey=True)
    for ax,(arm,title) in zip(axes.flat,LABELS.items()):
        sub=d[d.arm==arm].sort_values("step")
        ax.set_title(title,loc="left",fontsize=12)
        if prob:
            for k,name,color,mark in [("phone_p_mean","Corrispondenze dev","#13676f","o"),("permuted_sign_mean","Assegnazione casuale del segno","#a35821","x")]:
                ax.plot(sub.step,100*sub[k],linestyle="--" if mark=="x" else "-",color=color,marker=mark,label=name,ms=4)
        else:
            for k,col,mark,sty in [(10,"#185987","o","-"),(5,"#ce6b30","s","--"),(1,"#4d8074",".",":")]:
                ax.plot(sub.step,100*sub["lexical"+str(k)]/sub.n,sty,color=col,marker=mark,ms=3,alpha=.93,label="Top "+str(k))
            ax.set_ylim(-.22,4.65)
            ax.set_yticks([0,100/92,200/92,300/92,400/92])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.1f}%".replace(".",",")))
        ax.set_xlim(0,2850); ax.set_xticks([0,1000,2000,2700])
    fig.suptitle("Probabilità media delle 40 corrispondenze fonetiche dev" if prob else
                 "Ranking lessicale sul dev di Lineare B",x=.07,y=.985,ha="left",fontsize=17,fontweight="bold")
    fig.text(.07,.926,"P(segno | fonema) sui pesi salvati. Ogni punto è un checkpoint verificato." if prob else
             "92 forme per checkpoint. Un centro equivale a 1,09 punti percentuali.",fontsize=10.5)
    fig.supxlabel("Update di Adam",y=.08,fontsize=11)
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",ncol=len(names),frameon=False,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.075,right=.985,top=.84,bottom=.18,hspace=.34,wspace=.16)
    fig.savefig(ROOT/path,bbox_inches="tight");plt.close(fig)


def training(path="loss_lessico.png"):
    f=pd.read_csv(ROOT/"frozen_analysis.csv");f=f[f.arm=="lag1"].sort_values("step")
    tr=pd.read_csv(ROOT/"training_logs.csv");tr=tr[(tr.arm=="D")&(tr.step.between(2451,2500))].sort_values("step")
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    ax=axes[0];ax.plot(tr.step,tr.loss,label="Loss totale",color="#185987")
    ax.plot(tr.step,tr.nll,label="NLL",color="#c76735"); ax.plot(tr.step,tr.alignment*.5,label="0,5 × penalità",color="#4d8074")
    ax.set_title("Gap 0,50 · ultimi cinque round",loc="left");ax.set_xlabel("Update di Adam");ax.legend(frameon=False,fontsize=8)
    ax=axes[1];ax.plot(f.step,100*f.mean_gold_p,marker=".",label="Massa media sulle forme gold",color="#145865")
    ax.plot(f.step,100*f.mean_top1_p,marker=".",label="Probabilità media del primo candidato",color="#c76735")
    ax.set_title("Lag1 · distribuzione lessicale sul dev",loc="left")
    ax.set_xlabel("Update di Adam");ax.set_ylabel("Probabilità media (%) · scala log");ax.set_yscale("log")
    ax.legend(frameon=False,fontsize=8,loc="lower right");fig.tight_layout()
    fig.savefig(ROOT/path,bbox_inches="tight");plt.close(fig)


def pairs(path="coppie_fonetiche.png"):
    from matplotlib.colors import LogNorm
    data = pd.read_csv(ROOT / "phone_correspondences.csv")
    pairs = sorted(set(zip(data.unicode_reading, data.known_ipa)))
    ylabel = [f"{phone} → {reading}" for reading, phone in pairs]
    widths = [data.loc[data.arm == arm, "step"].nunique() for arm in LABELS]
    fig, axes = plt.subplots(1, len(LABELS), figsize=(13.1, 9.9), sharey=True,
                             gridspec_kw={"width_ratios": widths})
    for ax, (arm, title) in zip(axes, LABELS.items()):
        sub = data[data.arm == arm]
        mat = sub.pivot(index=["unicode_reading", "known_ipa"], columns="step",
                        values="probability").reindex(pairs)
        assert mat.notna().all().all()
        ax.grid(False)
        im = ax.imshow(mat.clip(lower=1e-8).values, aspect="auto", interpolation="nearest",
                       cmap="viridis", norm=LogNorm(vmin=1e-8, vmax=1.))
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(len(mat.columns)), labels=mat.columns, rotation=55, fontsize=8)
        ax.set_yticks(range(len(pairs)), labels=ylabel, fontsize=7)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.095, right=.955, top=.895, bottom=.16, wspace=.13)
    fig.suptitle("Quali corrispondenze ricevono probabilità nei checkpoint?",
                 x=.09, y=.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(.09,.94,"Ogni riga associa un fonema greco alla lettura nota di un segno. Ogni colonna è un update osservato. Scala logaritmica comune.",fontsize=10)
    bar = fig.colorbar(im, cax=fig.add_axes([.22,.067,.57,.016]), orientation="horizontal",
                       ticks=[1e-8, 1e-6, 1e-4, 1e-2, 1.])
    bar.set_label("P(segno | fonema) · valori ≤ 10⁻⁸ nel primo colore")
    fig.savefig(ROOT / path, bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ROOT = args.source.resolve()
    destination = (args.out or ROOT).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    grid(destination/"accuratezza.png")
    grid(destination/"fonetica.png", True)
    training(destination/"loss_lessico.png")
    pairs(destination/"coppie_fonetiche.png")
