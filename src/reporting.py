"""Generate publication figures and LaTeX tables from recorded outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation import metrics

PALETTE = ["#635353", "#365968", "#63735e", "#a55648", "#705e7e", "#97723d"]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def reports(out):
    out = Path(out)
    predictions = out / "test_predictions.csv"
    if not predictions.exists():
        raise FileNotFoundError("Run python run.py train before rendering evaluation outputs")
    pred = pd.read_csv(predictions)
    names = ["M0","M1","M2","M3","M4"]
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.prop_cycle":plt.cycler(color=PALETTE), "font.size":10})
    y = pred.y
    rows = [{"model": name, **metrics(y, pred[name])} for name in names]
    main = pd.DataFrame(rows)
    main.to_csv(out/"model_metrics.csv", index=False)
    for filename, lx, ly, method in [
        ("fig_roc", "False positive rate", "True positive rate", roc_curve),
        ("fig_precision_recall", "Recall", "Precision", precision_recall_curve),
    ]:
        fig, ax = plt.subplots(figsize=(5.2,3.7))
        for name in names:
            x, z, _ = method(y, pred[name])
            if method == precision_recall_curve:
                x, z = z, x
            ax.plot(x,z,label=name)
        if method == roc_curve:
            ax.plot([0,1],[0,1],":",color="#9b9590")
        ax.set(xlabel=lx,ylabel=ly,xlim=(0,1),ylim=(0,1.02))
        ax.legend(loc="lower right", frameon=False, ncol=2)
        save(fig, plots/f"{filename}.pdf")

    fig, axes = plt.subplots(1,5,figsize=(10,2.55),sharey=True)
    for ax,row in zip(axes,rows):
        values = np.array([[row["tn"],row["fp"]],[row["fn"],row["tp"]]])
        ax.imshow(values, cmap="bone_r", vmin=0, vmax=4200)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{values[i,j]:,}",ha="center",va="center",
                        color="white" if values[i,j]>2000 else "#403737")
        ax.set(xticks=[0,1], xticklabels=["OR","CG"], yticks=[0,1], yticklabels=["OR","CG"],
               title=row["model"],xlabel="Predicted")
    axes[0].set_ylabel("Observed")
    save(fig,plots/"fig_confusion.pdf")

    source = out/"policy_predictions.csv"
    if source.exists():
        policy = pd.read_csv(source)
        fig, ax = plt.subplots(figsize=(5.2,3.7))
        ax.plot([0,1],[0,1],":",color="#9b9590")
        for k in ("style_raw","lexical_raw","style","lexical","score"):
            observed, estimated=calibration_curve(policy.y,policy[k],n_bins=10)
            ax.plot(estimated,observed,marker=".",label=k)
        ax.set(xlabel="Mean score",ylabel="Observed generated fraction")
        ax.legend(frameon=False,ncol=2)
        save(fig,plots/"fig_calibration.pdf")

    for csv, file, group, value, label, count in [
        ("permutation_importance.csv","fig_importance","feature","auc_drop","ROC-AUC drop",12),
        ("ablation_results.csv","fig_ablation","removed_group","auc_change","ROC-AUC change",8),
        ("category_transfer.csv","fig_category","category","auc","M4 ROC-AUC",10),
        ("length_control_results.csv","fig_length","model","auc","ROC-AUC on exact-length-matched subset",4),
        ("grouped_evaluation.csv","fig_grouped","split","auc","M4 ROC-AUC",2),
        ("generator_transfer.csv","fig_generator","model","auc","Related-source transfer ROC-AUC",15),
    ]:
        path = out/csv
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if file in ("fig_category","fig_grouped"):
            table = table[table.model.eq("M4")]
        if file == "fig_length":
            table = table[table.subset.eq("exact length matched")]
        table = table.head(count).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, max(2.4, len(table)*.35+1.1)))
        ax.barh(table[group].fillna("None").astype(str).str.replace("_"," "), table[value],color=PALETTE[0])
        ax.set_xlabel(label)
        save(fig,plots/f"{file}.pdf")

    for csv, name, x, curves, labels, xlabel, ylabel in [
        ("uncertainty_results.csv","fig_risk_coverage","coverage",["risk"],"method",
         "Coverage","Selective risk"),
        ("moderation_results.csv","fig_moderation","capacity",["detected","false_alerts"],"method",
         "Daily inspection capacity","Expected reviews"),
    ]:
        if not (out/csv).exists():
            continue
        data = pd.read_csv(out/csv)
        fig, ax = plt.subplots(figsize=(5.5,3.7))
        for method, part in data.groupby(labels, sort=False):
            if method == "threshold":
                continue
            for value in curves:
                label = method if len(curves) == 1 else method+" "+value.replace("_"," ")
                ax.plot(part[x],part[value],marker=".",label=label)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.legend(frameon=False,fontsize=8)
        save(fig,plots/f"{name}.pdf")

    fig, ax = plt.subplots(figsize=(4.3,3.3))
    y.map({0:"Original",1:"Generated"}).value_counts().plot.bar(ax=ax, color=PALETTE[:2],rot=0)
    ax.set_ylabel("Held-out reviews")
    save(fig,plots/"fig_class_distribution.pdf")

    tex = out/"latex"
    tex.mkdir(exist_ok=True)
    display = main[["model","accuracy","precision","recall","f1","auc"]].copy()
    display.accuracy *= 100
    display.columns = ["Model","Accuracy (%)","Precision","Recall","F1","AUC"]
    # Use explicit escaping, independent of pandas's optional Jinja-based LaTeX renderer.
    lines = [r"\begin{tabular}{lrrrrr}",r"\toprule",
             r"Model & Accuracy (\%) & Precision & Recall & F1 & AUC \\",r"\midrule"]
    for name, acc, precision, recall, f1, auc in display.itertuples(index=False,name=None):
        lines.append(f"{name} & {acc:.2f} & {precision:.3f} & {recall:.3f} & {f1:.3f} & {auc:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tex/"table_perf.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Evaluation files and figures written to {out}")

