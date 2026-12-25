"""Figures reproductibles et dossier de synthèse du prototype."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import config

INK = "#142C43"
TEAL = "#007C79"
ORANGE = "#C44F24"
BLUE = "#3564AA"
GRAY = "#52667B"
LIGHT = "#E3EBF0"


def num(x, n=1):
    return f"{x:.{n}f}".replace(".", ",") if np.isfinite(x) else "—"


def pct(x):
    return num(100*x) + " %"


def label(r):
    return r.sujet.split(" - ")[0].replace("Sujet ", "S") + " · " + r.lunettes.lower()


def graphs(out, summary, trace, events, sweep, robust, ml):
    plt.rcParams.update({"font.size":11, "axes.titlesize":13,"axes.titleweight":"bold",
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.edgecolor":LIGHT,"axes.labelcolor":GRAY,"text.color":INK,
        "xtick.color":GRAY,"ytick.color":GRAY,"axes.titlepad":12,
        "legend.frameon":False,"axes.axisbelow":True, "grid.color":LIGHT})
    def save(fig, name):
        fig.savefig(out / (name+".png"), dpi=180, facecolor="white")
        plt.close(fig)

    labels = [label(r) for r in summary.itertuples()]
    fig, ax = plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    for a, col, title, color, unit in zip(ax, ["clign_min","clign_ms"],
            ["Clignements par minute suivie","Durée moyenne d’un clignement"],
            [TEAL,BLUE],[""," ms"]):
        vals = summary[col].fillna(0)
        bars=a.barh(labels, vals, height=.53, color=color)
        a.invert_yaxis()
        a.bar_label(bars, labels=[num(x)+unit if np.isfinite(x) else "—" for x in summary[col]],padding=5)
        a.set_xlim(0, max(vals.max(),1)*1.45)
        a.set_title(title,loc="left")
        a.grid(axis="x")
        a.tick_params(length=0)
    save(fig,"01_clignements")

    fig, axes = plt.subplots(1,2,figsize=(11,4.1),layout="constrained",sharey=True)
    for a, typ, title, color in zip(axes, ["clignement","longue"],
            ["Clignement normal","Fermeture prolongée"],[TEAL,ORANGE]):
        subset=events[events.type == typ].sort_values("duree_ms") if len(events) else events
        if subset.empty:
            a.text(.5,.5,"Aucun épisode",ha="center",transform=a.transAxes)
            continue
        e = subset.iloc[len(subset)//2]
        t = trace[(trace.video==e.video) & trace.t_s.between(e.debut_s-.65,e.fin_s+.65)]
        a.axvspan(0,e.duree_ms/1000,color=color,alpha=.12)
        a.plot(t.t_s-e.debut_s,t.ear,color=color,lw=2)
        a.axhline(t.seuil.iloc[0],color=INK,ls="--",lw=1.3,label="Seuil personnel")
        a.set_title(f"{title}  ·  {e.duree_ms:.0f} ms",loc="left")
        a.set_xlabel(f"Temps relatif (s)    /    {label(summary[summary.video==e.video].iloc[0])} à {num(e.debut_s,2)} s")
        a.grid(axis="y")
        a.legend(loc="lower right",fontsize=9)
        a.set_ylim(0,.5)
    axes[0].set_ylabel("Ouverture des yeux (EAR)")
    save(fig,"02_episodes")

    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    totals=sweep.groupby("ratio").sum(numeric_only=True)
    for a,col,color,title in zip(axes,["clignements","longues"],[TEAL,ORANGE],
                                ["Clignements normaux","Fermetures d’au moins 1 s"]):
        x=totals.index.to_numpy()*100
        a.plot(x, totals[col], color=color,marker="o",lw=2.2)
        a.axvline(config.EAR_CLOSED_RATIO*100,color=GRAY,ls="--",label="Réglage actuel")
        for xx,y in zip(x,totals[col]):
            a.annotate(str(y),(xx,y),xytext=(0,9),textcoords="offset points",ha="center")
        a.set_xticks(x)
        a.set_ylim(0, max(1,totals[col].max())*1.28)
        a.set_xlabel("Seuil en % de la référence")
        a.set_title(title,loc="left")
        a.grid(axis="y")
    save(fig,"03_sensibilite")

    fig,a = plt.subplots(figsize=(11,3.8),layout="constrained")
    data=robust.groupby("condition").sum(numeric_only=True).loc[["original","sombre","occlusion"]]
    x=np.arange(len(data))
    for col,offset,color,legend in [("localises",-.16,BLUE,"Visage localisé"),("retenus",.16,TEAL,"Mesure conservée")]:
        b=a.bar(x+offset,100*data[col]/data.n,width=.30,color=color,label=legend)
        a.bar_label(b,labels=[pct(v) for v in data[col]/data.n],padding=4)
    a.set_xticks(x,["Image originale","Luminosité à 15 %","Masque sur les yeux"])
    a.set_ylim(0,119)
    a.set_ylabel("Part des images (%)")
    a.grid(axis="y")
    a.legend(loc="upper center",bbox_to_anchor=(.5,1.16),ncol=2)
    save(fig,"04_robustesse")

    fig, (a,b)=plt.subplots(1,2,figsize=(11,4.45),layout="constrained")
    matrix=np.array(ml["confusion_matrix"])
    rates=matrix/np.maximum(matrix.sum(axis=1, keepdims=True),1)
    a.imshow(rates,cmap=LinearSegmentedColormap.from_list("teal",["#EDF6F6", TEAL]),vmin=0,vmax=1)
    for (i,j),v in np.ndenumerate(matrix):
        a.text(j,i,f"{v}\n{pct(rates[i,j])}",ha="center",va="center",color="white" if rates[i,j]>.55 else INK)
    ticks=["N"+str(c) for c in ml["classes"]]
    a.set_xticks(range(len(ticks)),ticks)
    a.set_yticks(range(len(ticks)),ticks)
    a.set_ylabel("Niveau de référence")
    a.set_xlabel("Niveau prédit")
    a.set_title("Matrice de confusion",loc="left")
    x=np.arange(2)
    for offset,color,suffix,legend in [(-.17,GRAY,"_avant","Avant"),(.17,TEAL,"","Après")]:
        bars=b.bar(x+offset,[ml["accuracy"+suffix],ml["f1_macro"+suffix]],.32,color=color,label=legend)
        b.bar_label(bars,labels=[num(v.get_height(),3) for v in bars],padding=4)
    b.set_xticks(x,["Accord global","F1 macro"])
    b.set_ylim(0,1.14)
    b.grid(axis="y")
    b.legend(loc="upper center",ncol=2,fontsize=10)
    b.set_title("Accord avec les références",loc="left")
    save(fig,"05_validation")

    fig,axes=plt.subplots(len(summary),1,figsize=(11,2.25*len(summary)),layout="constrained",squeeze=False)
    for a, r in zip(axes[:,0],summary.itertuples()):
        t=trace[trace.video==r.video]
        a.fill_between(t.t_s,0,t.fermeture_30s*100,color=TEAL,alpha=.18)
        a.plot(t.t_s,t.fermeture_30s*100,color=TEAL,lw=1.6)
        a.set_title(label(r)+" lunettes",loc="left",fontsize=11)
        a.set_ylabel("Sous le seuil (%)",color=TEAL)
        a.set_ylim(0,max(35,t.fermeture_30s.max()*110))
        a.grid(axis="y")
        b=a.twinx()
        b.step(t.t_s,t.niveau,where="post",color=ORANGE,lw=1.3)
        b.set_yticks(range(4))
        b.set_ylim(-.05,3.3)
        b.set_ylabel("Alerte",color=ORANGE)
        a.set_xlim(0,summary.duree_s.max())
    axes[-1,0].set_xlabel("Temps depuis le début de la vidéo (s)")
    save(fig,"06_chronologie")


def render(out, summary, trace, events, sweep, robust, audit, predictions):
    graphs(out, summary, trace, events, sweep, robust, audit["apprentissage"])
    if "comparaison_n2" in audit:
        from src.comparaison_n2 import plots
        plots(out, predictions, audit["comparaison_n2"])
    document(out, summary, events, sweep, robust, audit)


def document(out, df, events, sweep, robust, audit):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import simpleSplit, ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from matplotlib.font_manager import findfont, FontProperties

    for name,weight in [("Reg","normal"),("Bold","bold")]:
        pdfmetrics.registerFont(TTFont(name,findfont(FontProperties(family="DejaVu Sans",weight=weight))))
    path=config.BASE_DIR/"output"/"pdf"/"Evaluation_somnolence.pdf"
    path.parent.mkdir(parents=True,exist_ok=True)
    c=Canvas(str(path),pagesize=A4)
    c.setTitle("Détection de la somnolence | Évaluation expérimentale")
    w,h=A4
    width=w-84
    ml=audit["apprentissage"]

    def text(x,y,value,size=10,color=INK,bold=False,right=False):
        c.setFillColor(HexColor(color))
        c.setFont("Bold" if bold else "Reg",size)
        (c.drawRightString if right else c.drawString)(x,h-y,str(value))

    def rule(y):
        c.setStrokeColor(HexColor(LIGHT))
        c.line(42,h-y,w-42,h-y)

    def page(i,section,title):
        if i>1:
            c.showPage()
        text(42,41,"VISION PAR ORDINATEUR     /     PFA",9,TEAL,True)
        text(w-42,41,section.upper(),9,GRAY,True,True)
        rule(55)
        text(42,94,title,21,INK,True)
        rule(792)
        text(42,812,"Somnolence au volant    /    Évaluation expérimentale",8.5,GRAY)
        text(w-42,812,f"{i:02}   /   {8 if 'comparaison_n2' in audit else 6:02}",9,TEAL,True,True)

    def paragraph(y,s,color=GRAY,size=10.2):
        for line in simpleSplit(s,"Reg",size,width):
            text(42,y,line,size,color)
            y+=size*1.52
        return y

    def heading(y,s):
        text(42,y,s,13,TEAL,True)

    def figure(top,name,maxheight=230):
        img=ImageReader(str(out/(name+".png")))
        iw,ih=img.getSize()
        scale=min(width/iw,maxheight/ih)
        c.drawImage(img,(w-iw*scale)/2,h-top-ih*scale,iw*scale,ih*scale)
        return top+ih*scale

    def table(top,headers,rows,weights):
        widths=np.asarray(weights)*width/sum(weights)
        for i,row in enumerate([headers,*rows]):
            y=top+i*23
            c.setFillColor(HexColor(INK if i==0 else ("#F0F5F7" if i%2 else "#FFFFFF")))
            c.rect(42,h-y-23,width,23,stroke=0,fill=1)
            x=42
            for j,(value,cell) in enumerate(zip(row,widths)):
                font="Bold" if not i or not j else "Reg"
                size=min(9.2,(cell-10)/max(1,pdfmetrics.stringWidth(str(value),font,1)))
                text(x+6 if not j else x+cell-6,y+15,value,size,"#FFFFFF" if not i else INK,
                     font=="Bold",bool(j))
                x+=cell
        return top+23*(len(rows)+1)

    page(1,"Résultats","Détection de la somnolence au volant")
    count = f"{audit['images']:,}".replace(",", " ")
    paragraph(122,f"Le prototype analyse {count} images en {len(df)} séquences de {num(audit['secondes'])} secondes au total. Les vidéos montrent {audit['sujets']} personnes avec et sans lunettes. Les événements ci-dessous sont détectés par les règles temporelles.")
    for i,(v,key) in enumerate([(df.clignements.sum(),"Clignements"),(df.longues.sum(),"Fermetures ≥ 1 s"),
                               (df.baillements.sum(),"Bâillements"),(df.hochements.sum(),"Hochements")]):
        x=42+i*130
        text(x,204,v,24,TEAL,True)
        text(x,221,key,9.1,GRAY,True)
    figure(249,"01_clignements")
    heading(466,"Observations par séquence")
    y=table(483,["Lunettes","Durée (s)","Clign.","≥ 1 s","Bâill.","Hoch.","N1","N2","N3"],
        [[label(r),num(r.duree_s),r.clignements,r.longues,r.baillements,r.hochements,
          r.alerte1,r.alerte2,r.alerte3] for r in df.itertuples()],[100,73,57,49,49,49,38,38,38])
    paragraph(y+19,"N1, N2 et N3 comptent les montées vers chaque niveau. Une même fermeture peut provoquer plusieurs montées. Les taux par minute excluent la calibration et les images sans mesure exploitable.",size=9.5)
    heading(685,"Ce que ces résultats permettent de dire")
    paragraph(709,"La fréquence des clignements varie selon la personne et la séquence. Les prises avec et sans lunettes montrent des comportements différents. Leur comparaison ne permet donc pas d’isoler l’effet des lunettes. Le prototype reste expérimental et ne doit pas guider une décision de conduite.")

    page(2,"Indicateur oculaire","Du clignement à la fermeture prolongée")
    paragraph(123,"L’EAR rapporte la moyenne de deux distances verticales à la largeur de l’œil [1]. La moyenne des deux yeux baisse quand les paupières se rapprochent. Le programme estime une référence personnelle sur trois secondes, puis applique un seuil relatif.")
    figure(180,"02_episodes")
    paragraph(390,"Deux épisodes proches de la durée médiane de leur catégorie. La bande colorée indique l’épisode retenu. Le temps zéro correspond au premier passage sous le seuil. Un retour rapide au-dessus du seuil termine un clignement.",size=9.5)
    y=table(446,["Lunettes","Référence","Seuil","Ouvert","Clignement","≥ 1 s","Durée (ms)"],
            [[label(r),num(r.ref,3),num(r.seuil,3),num(r.ear_ouvert,3),num(r.ear_clignement,3),
              num(r.ear_longue,3),num(r.clign_ms)] for r in df.itertuples()],[89,77,56,60,85,56,82])
    paragraph(y+20,"« Ouvert » donne l’EAR moyen au-dessus du seuil. Les deux colonnes suivantes donnent la médiane des EAR minimaux par épisode. La durée est la moyenne des clignements. Un tiret indique qu’aucun épisode ne permet le calcul.",size=9.5)
    heading(659,"Pourquoi mesurer la durée ?")
    paragraph(683,"Une paupière peut descendre aussi bas lors d’un clignement que lors d’une fermeture longue. Le moteur accepte un clignement de 100 à 400 ms, signale un ralentissement au-delà de 400 ms, puis relève l’alerte à 1 et 2 secondes. Une interruption de suivi annule l’épisode oculaire en cours. Ces durées sont des réglages du prototype à vérifier sur des séquences annotées.")

    page(3,"Analyse de sensibilité","Quel seuil retenir pour les yeux ?")
    paragraph(123,"Le programme rejoue les mêmes mesures en modifiant uniquement la fraction de l’EAR de référence. Les deux courbes additionnent les événements de toutes les séquences. Le trait vertical indique la configuration utilisée en direct.")
    figure(182,"03_sensibilite")
    totals=sweep.groupby("ratio").longues.sum()
    paragraph(393,f"À 74 %, 78 % et 82 %, le moteur compte respectivement {totals[.74]}, {totals[.78]} et {totals[.82]} fermetures longues. Un seuil plus haut peut fusionner plusieurs baisses de l’EAR. Le choix de 78 % reste provisoire, car ce test mesure la sensibilité des résultats au réglage.",INK)
    heading(478,"Quand le système déclenche une alerte")
    table(496,["Niveau","Déclencheurs possibles","Retour visuel"],
          [["N0","Aucun signe retenu","Vert"],
           ["N1","Clignement lent, bâillement ou tête inclinée","Jaune"],
           ["N2","Fermeture ≥ 1 s ou hochement prononcé","Orange"],
           ["N3","Fermeture ≥ 2 s ou deux signes en 3 s","Rouge"]],[65,325,112])
    paragraph(639,"Une ouverture de bouche (MAR > 0,60) pendant 2 s indique un bâillement possible. Le moteur surveille aussi une baisse de tête de 12° ou 18° pendant 0,8 s. Parler, se tourner ou regarder vers le bas peuvent produire des signaux semblables.")
    paragraph(718,"L’affichage indique le temps sous le seuil pendant les 30 dernières secondes, en excluant les interruptions. Cette mesure inclut les clignements et diffère du PERCLOS fondé sur une fermeture anatomique de 80 % [3].",size=9.5)

    page(4,"Robustesse","Quand les yeux sont masqués")
    data=robust.groupby("condition").sum(numeric_only=True)
    n=int(data.loc["original","n"])
    paragraph(123,f"Sur {n} instants espacés d’environ une seconde, trois traitements séparés reçoivent la même scène. La luminosité est multipliée par 0,15 ou un rectangle sombre recouvre les yeux. Les lunettes sont présentes dans les vidéos d’origine.")
    figure(177,"04_robustesse")
    heading(385,"Disponibilité des mesures par condition")
    names={"original":"Original","sombre":"Sombre","occlusion":"Masque"}
    y=table(400,["Essai","Lunettes","Images","Localisées","Retenues","Écart EAR","Bascules"],
        [[names[r.condition],r.lunettes,r.n,r.localises,r.retenus,num(r.ecart_abs,4),pct(r.changement) if np.isfinite(r.changement) else "—"]
        for r in robust.itertuples()],[76,70,62,80,72,73,72])
    y=paragraph(y+20,"L’écart absolu moyen et les changements de côté du seuil sont calculés sur les paires exploitables. En faible lumière, une bascule correspond à un changement de classement de l’œil. Les tirets indiquent qu’aucune paire ne permet le calcul.",size=9.4)
    heading(656,"Un visage localisé peut cacher des yeux invisibles")
    masked=data.loc["occlusion"]
    paragraph(681,f"MediaPipe localise {int(masked.localises)} visages malgré le masque. Après filtrage, le nombre de mesures exploitables tombe à {int(masked.retenus)} sur {n} images masquées. Le filtre suspend le suivi si la zone centrale d’un œil est presque uniforme. Les reflets, une main en mouvement et la conduite nocturne réelle restent à tester.")

    page(5,"Validation","Le modèle reproduit-il les niveaux d’alerte ?")
    pseudo="regles" in ml["label_sources"]
    protocol = ("La nouvelle forêt utilise quatre maxima sur six secondes et des simulations réservées à l’apprentissage." if ml.get("synthetic_training") else "Les annotations externes sont utilisées seules, avec les 27 variables initiales.")
    paragraph(122,f"Chaque sujet est testé à part sur un total de {ml['n_samples']} fenêtres réelles. {protocol} Les tableaux de cette page portent sur la sortie brute du modèle final évalué par pli.")
    figure(174,"05_validation")
    heading(410,"Le F1 macro donne le même poids à chaque niveau")
    y=table(426,["Niveau","Effectif","Précision","Rappel","F1"],
            [[f"N{k}",v["support"],pct(v["precision"]),pct(v["recall"]),num(v["f1"],3)]
            for k,v in ml["per_class"].items()],[87,88,100,94,80])
    worst=min(ml["per_class"],key=lambda k:ml["per_class"][k]["recall"])
    v=ml["per_class"][worst]
    y=paragraph(y+20,f"Le F1 macro passe de {num(ml['f1_macro_avant'],3)} à {num(ml['f1_macro'],3)}. Le rappel le plus faible concerne N{worst} ({pct(v['recall'])} sur {v['support']} fenêtres). Les fenêtres successives se recouvrent fortement.",INK)
    paragraph(y+6,("Les cibles sont produites par les règles. L’accord mesure leur reproduction. Une validation de la somnolence exige des annotations indépendantes et davantage de personnes." if pseudo else "Les cibles proviennent des annotations fournies. Leur qualité et la diversité des sujets déterminent la portée des scores."),ORANGE,9.7)
    heading(687,"Sources et données")
    for i,(name,url) in enumerate([
        ("[1] Soukupová et Čech (2016). Real-Time Eye Blink Detection using Facial Landmarks.",
         "https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf"),
        ("[2] Abtahi et al. (2014). YawDD, jeu de données indiqué par le projet.",
         "https://doi.org/10.1145/2557642.2563678"),
        ("[3] Abe (2023). PERCLOS-based technologies for detecting drowsiness.",
         "https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/"),
        ("[4] Google AI Edge. Face Landmarker, modèle utilisé pour les mesures.",
         "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker")]):
        yy=710+17*i
        text(42,yy,name,9,BLUE)
        c.linkURL(url,(42,h-yy-2,w-42,h-yy+11),relative=0)
    page(6,"Méthode","Lire les alertes dans le temps")
    paragraph(122,"La courbe verte donne la proportion du temps suivi sous le seuil oculaire. La courbe orange indique le niveau des règles, qui tient aussi compte de la bouche, de la posture et du maintien des alertes.")
    figure(171,"06_chronologie",382)
    heading(583,"Choix du modèle de repérage")
    table(600,["Solution","Repères","Indicateurs accessibles"],
          [["MediaPipe [4]","478 points 3D","Yeux, bouche, pose et iris"],
           ["dlib [5]","68 points 2D","Yeux, bouche et pose par projection"]],[126,116,262])
    paragraph(693,"MediaPipe fournit un suivi vidéo et un maillage dense avec un seul modèle local. Le projet utilise ses repères en pixels pour l’EAR, le MAR et la pose par solvePnP. Cette comparaison porte sur les fonctions disponibles. Seul MediaPipe a été chronométré.",size=9.7)
    text(42,759,"[5] dlib. Exemple officiel de localisation de 68 points du visage.",9,BLUE)
    c.linkURL("https://dlib.net/face_landmark_detection.py.html",(42,h-762,w-42,h-748),relative=0)
    if "comparaison_n2" in audit:
        comp=audit["comparaison_n2"]
        scores=comp["globales"]
        before, after=scores["memoire"], scores["apres"]
        page(7,"Comparaison   /   Sortie brute","Le niveau 2 est-il mieux reconnu ?")
        paragraph(124,f"Sur les mêmes {after['n2']} fenêtres N2, la forêt retrouve {after['vrais_n2']} cibles contre {before['vrais_n2']} auparavant. Les cases encadrées montrent ces correspondances. Chaque ligne donne la répartition des prédictions pour un niveau des règles.")
        figure(179,"07_matrices_n2")
        heading(406,"Quelle modification explique le progrès ?")
        variants=[("memoire","27 variables initiales"),("augmente_27","27 avec simulations"),
                  ("augmente_7","7 avec simulations"),("apres","4 avec simulations")]
        table(423,["Modèle","Accord","F1 macro","Rappel N2","Faux N2"],
              [[name,pct(scores[k]["accord"]),num(scores[k]["f1_macro"],3),
                pct(scores[k]["rappel_n2"]),scores[k]["faux_n2"]] for k,name in variants],
              [165,76,80,92,80])
        paragraph(560,f"Les simulations apportent {sum(ml['synthetic_training'].values())} fenêtres d’entraînement, dont {ml['synthetic_training']['2']} de niveau 2. Les 120 séquences de signaux combinent yeux, bouche et posture. Les deux personnes filmées restent séparées entre apprentissage et test.")
        paragraph(621,"La version à sept variables garde trois durées en cours et quatre maxima. La version retenue conserve les plus longues durées de fermeture, d’ouverture de bouche et d’inclinaison, ainsi que la plus forte baisse de tête au cours des six dernières secondes.")
        paragraph(695,"Les variantes ont été comparées et choisies sur ces deux personnes. Ces scores exploratoires mesurent la reproduction des règles. Des vidéos annotées et inédites sont nécessaires pour évaluer la généralisation.",ORANGE)
        page(8,"Comparaison   /   Affichage","Que reste-t-il après le lissage ?")
        figure(116,"08_scores_n2",168)
        paragraph(305,"Les barres ci-dessus comparent les sorties brutes. Pour l’affichage, le programme lisse les probabilités, applique un vote et maintient brièvement le niveau avant de le réduire.",size=9.7)
        display=[("avant_lisse","Ancien modèle"),("apres_filtre_initial","Nouveau, filtre initial"),("apres_lisse","Nouveau, filtre court")]
        table(347,["Affichage","N2 trouvés","Faux N2","Précision N2","Rappel N2","F1 N2"],
              [[title,scores[k]["vrais_n2"],scores[k]["faux_n2"],pct(scores[k]["precision_n2"]),
                pct(scores[k]["rappel_n2"]),num(scores[k]["f1_n2"],3)] for k,title in display],
              [133,79,61,94,80,58])
        figure(459,"09_chronologie_n2",157)
        filtered=scores["apres_lisse"]
        found=sum(r["apres_lisse"]>0 for r in comp["episodes"])
        counts=" et ".join(str(v["apres"]["n2"]) for v in comp["par_sujet"].values())
        heading(648,"Des fenêtres voisines décrivent souvent le même geste")
        paragraph(672,f"Les sujets totalisent respectivement {counts} fenêtres N2. Après lissage, au moins une fenêtre correspond dans {found} des {len(comp['episodes'])} épisodes. Le filtre court utilise trois votes, un coefficient de 0,5 et un maintien de 150 ms.")
        paragraph(731,f"Les {filtered['faux_n2']} faux positifs comptent des fenêtres, pas des alertes distinctes. Le niveau de référence vient du moteur de règles.",ORANGE,9.8)
    c.save()
    print(path)
