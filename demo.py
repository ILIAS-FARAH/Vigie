"""Construit la démonstration HTML hors ligne à partir des sorties locales."""
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import pandas as pd
import config


def main():
    out=config.BASE_DIR / "evaluation"
    dest=out/"videos"
    dest.mkdir(exist_ok=True)
    trace=pd.read_csv(out/"chronologie.csv")
    events=pd.read_csv(out/"episodes.csv")
    predictions=pd.read_csv(config.RESULTS_DIR/"predictions_hors_sujet.csv")
    columns=["memoire","apres","avant_lisse","apres_lisse"]
    trace=trace.merge(predictions[["video","time_s",*columns]].rename(columns={"time_s":"t_s"}),
                      on=["video","t_s"],how="left",validate="one_to_one")
    data=[]
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for idx, r in enumerate(pd.read_csv(out/"synthese.csv").itertuples(),1):
        source=config.RESULTS_DIR / f"{Path(r.video).stem}_annotee.mp4"
        movie=dest/f"sequence_{idx}.mp4"
        if not movie.exists() or source.stat().st_mtime > movie.stat().st_mtime:
            tmp=movie.with_suffix(".part.mp4")
            subprocess.run([ffmpeg,"-loglevel","error","-y","-i",str(source),"-an","-c:v","libx264",
                            "-preset","veryfast","-threads","4","-crf","21","-pix_fmt","yuv420p",
                            "-movflags","+faststart",str(tmp)],check=True)
            tmp.replace(movie)
        rows=trace.loc[trace.video==r.video,["t_s","ear","mar","chute","niveau","fermeture_30s","motif",*columns]]
        episodes=events.loc[events.video==r.video].sort_values("debut_s")
        data.append(dict(name=r.sujet.split(" - ")[0]+" · "+r.lunettes.lower()+" lunettes",
                         src=movie.relative_to(out).as_posix(),threshold=r.seuil,seconds=r.duree_s,
                         rows=json.loads(rows.to_json(orient="values",double_precision=5)),
                         events=json.loads(episodes.to_json(orient="records"))))
        print(movie,flush=True)
    template=(config.BASE_DIR/"src"/"demo.html").read_text(encoding="utf-8")
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    (out/"index.html").write_text(template.replace("/*DATA*/",payload),encoding="utf-8")


if __name__ == "__main__":
    main()
