"""Comparaison appariée sur les fenêtres réelles exclues de l'apprentissage."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LEVELS = [0, 1, 2, 3]
MODELS = ["memoire", "augmente_27", "augmente_7", "apres", "avant_lisse", "apres_filtre_initial", "apres_lisse"]


def score(y, pred):
    matrix = confusion_matrix(y, pred, labels=LEVELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=LEVELS, zero_division=0)
    tp = int(matrix[2,2])
    return dict(n=len(y), accord=float(np.mean(y == pred)),
                precision_macro=float(precision.mean()), rappel_macro=float(recall.mean()),
                f1_macro=float(f1.mean()), f1_pondere=float(np.average(f1, weights=support)),
                n2=int(support[2]), vrais_n2=tp, faux_n2=int(matrix[:,2].sum()-tp),
                manques_n2=int(support[2]-tp), precision_n2=float(precision[2]),
                rappel_n2=float(recall[2]), f1_n2=float(f1[2]), matrice=matrix.tolist(),
                classes=[dict(niveau=i, effectif=int(support[i]), precision=float(precision[i]),
                              rappel=float(recall[i]), f1=float(f1[i])) for i in LEVELS])


def episodes_n2(predictions):
    """Un épisode est une suite de cibles N2 contiguës, séparée par vidéo."""
    for video, group in predictions.groupby("video"):
        clip=group.sort_values("time_s")
        positive=clip.label.eq(2)
        starts=(~positive | (clip.time_s.diff() > .25)).cumsum()
        for _, run in clip[positive].groupby(starts[positive]):
            first=run.time_s.iloc[0]
            row=dict(video=video, sujet=run.subject.iloc[0], debut_s=float(first),
                     fin_s=float(run.time_s.iloc[-1]), fenetres=len(run))
            for name in ("memoire", "apres", "avant_lisse", "apres_lisse"):
                hits=run[run[name]==2]
                row[name]=len(hits)
                row["delai_ms_"+name]=int(round(1000*(hits.time_s.iloc[0]-first))) if len(hits) else None
            yield row


def compare(predictions, out):
    out.mkdir(parents=True,exist_ok=True)
    if predictions.duplicated(["video","time_s"]).any():
        raise ValueError("Fenêtres dupliquées")
    models=[m for m in MODELS if m in predictions]
    summary, levels, total, subjects = [], [], {}, {}
    for group, part in [("Ensemble",predictions), *predictions.groupby("subject")]:
        results={}
        for key in models:
            m=score(part.label.to_numpy(), part[key].to_numpy())
            summary.append(dict(sujet=group,modele=key,**{k:v for k,v in m.items() if k not in ("matrice","classes")}))
            levels.extend(dict(sujet=group,modele=key,**row) for row in m["classes"])
            results[key]=m
        if group=="Ensemble":
            total=results
        else:
            subjects[group]=results
    episodes=list(episodes_n2(predictions))
    for rows, name in [(summary,"avant_apres"),(levels,"par_niveau"),(episodes,"episodes_n2")]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False,encoding="utf-8-sig",float_format="%.6f")
    for key in ("memoire","apres","avant_lisse","apres_lisse"):
        ticks=[f"N{i}" for i in LEVELS]
        pd.DataFrame(total[key]["matrice"],index=ticks,columns=ticks).to_csv(
            out/f"matrice_{key}.csv",index_label="reference")
    return dict(globales=total, par_sujet=subjects, episodes=episodes)


def plots(out, predictions, comparison):
    from src.rapport import plt, LinearSegmentedColormap, INK, TEAL, GRAY, LIGHT, ORANGE, pct, num
    def save(fig, name):
        fig.savefig(out/f"{name}.png",dpi=190,facecolor="white")
        plt.close(fig)
    scores=comparison["globales"]
    options=[("memoire","Avant",GRAY),("apres","Après",TEAL)]
    fig, axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,(key,title,color) in zip(axes,options):
        arr=np.asarray(scores[key]["matrice"])
        norm=arr/np.maximum(arr.sum(axis=1,keepdims=True),1)
        ax.imshow(norm,cmap=LinearSegmentedColormap.from_list("rates",["#eff4f7",color]),vmin=0,vmax=1)
        for (i,j),n in np.ndenumerate(arr):
            ax.text(j,i,f"{n}\n{pct(norm[i,j])}",ha="center",va="center",fontsize=10.5,
                    color="white" if norm[i,j]>.59 else INK)
        ax.add_patch(plt.Rectangle((1.51,1.51),.98,.98,fill=False,lw=2.4,edgecolor=ORANGE))
        ax.set_title(title+"   /   "+str(scores[key]["vrais_n2"])+" N2 retrouvés")
        for axis in (ax.set_xticks,ax.set_yticks):
            axis(LEVELS,[f"N{x}" for x in LEVELS])
        ax.set_xlabel("Prédiction brute")
        ax.set_ylabel("Niveau des règles")
    save(fig,"07_matrices_n2")
    fig,axes=plt.subplots(1,2,figsize=(11,3.75),layout="constrained")
    for ax,axis_title,ticks in zip(axes,["Niveau 2","F1 par niveau"],
                                  [["Précision","Rappel","F1"],["N0","N1","N2","N3"]]):
        for i,(key,title,color) in enumerate(options):
            m=scores[key]
            values=([m[k] for k in ("precision_n2","rappel_n2","f1_n2")] if len(ticks)==3
                    else [e["f1"] for e in m["classes"]])
            bars=ax.bar(np.arange(len(ticks))+(i-.5)*.39,values,.37,label=title,color=color)
            ax.bar_label(bars,labels=[num(v*100,1) for v in values],fontsize=9,padding=3)
        ax.set_title(axis_title,loc="left")
        ax.set_xticks(range(len(ticks)),ticks)
        ax.set_yticks([0,.25,.5,.75,1],["0","25","50","75","100 %"])
        ax.set_ylim(0,1.35)
        ax.legend(ncol=2,loc="upper center")
        ax.grid(axis="y")
    save(fig,"08_scores_n2")

    longest=predictions.loc[predictions.label.eq(2),"video"].value_counts().idxmax()
    t=predictions[predictions.video==longest].sort_values("time_s")
    fig,ax=plt.subplots(figsize=(11,3.4),layout="constrained")
    rows=[("label","Règles",INK), ("memoire","Avant",GRAY),("apres","Après",TEAL),
          ("avant_lisse","Avant lissé",GRAY),("apres_lisse","Après lissé",TEAL)]
    for i,(key,title,color) in enumerate(rows):
        ax.fill_between(t.time_s,i-.32,i+.32,color=LIGHT)
        ax.fill_between(t.time_s,i-.32,i+.32,where=t[key]==2,step="post",color=color)
        ax.text(t.time_s.max()+1,i,str((t[key]==2).sum()),va="center",fontsize=11,color=color)
    ax.set_xlim(0,t.time_s.max()+6)
    ax.set_yticks(range(len(rows)),[r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_title("Fenêtres classées N2   /   "+longest.removesuffix(".avi").replace("_"," "),loc="left")
    ax.set_xlabel("Temps dans la vidéo (s)     ·     À droite, nombre de fenêtres classées N2")
    ax.tick_params(length=0)
    save(fig,"09_chronologie_n2")
