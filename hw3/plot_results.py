"""Rebuild the report's training curves from saved numeric records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run, output):
    history=json.loads((Path(run)/"history.json").read_text())
    train=[row for row in history if "train_loss" in row]
    validation=[row for row in history if "val_loss" in row]
    fid=[row for row in history if "val_fid" in row]
    plt.rcParams.update({"font.size":7.5,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(5.5,1.65),layout="constrained")
    axes[0].plot([r["step"]/1000 for r in train],[r["train_loss"] for r in train],label="Training (100-step mean)",lw=1)
    axes[0].plot([r["step"]/1000 for r in validation],[r["val_loss"] for r in validation],"o-",label="Validation (EMA)",ms=2,lw=1)
    axes[0].set(xlabel="Training steps (thousands)",ylabel="Noise prediction MSE",yscale="log")
    axes[0].legend(fontsize=6.5)
    axes[1].plot([r["step"]/1000 for r in fid],[r["val_fid"] for r in fid],"o-",color="#d97921",ms=3)
    axes[1].set(xlabel="Training steps (thousands)",ylabel="Validation tutorial FID")
    for axis in axes:
        axis.grid(alpha=.2)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"),dpi=200)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",nargs="?",default="runs/ddpm_seed285")
    p.add_argument("--output",default="figures/loss_curves.pdf")
    args=p.parse_args()
    plot(args.run,args.output)
