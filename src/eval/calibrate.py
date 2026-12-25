"""Choix des paramètres sur le conducteur de validation, application au conducteur externe."""
import argparse
from itertools import product
from pathlib import Path

from src.dmd import AUDIT, INTERIM, REPORTS, load, save
from src.eval.episodes import CLOSED, OPEN, read, score_session, summarize

ROOT = REPORTS / "dmd_cv"


def timelines(subject: int, predictions: list[dict], annotations: list[dict], audit: dict) -> list:
    """Probabilités des états stables sur la grille P1. Les trous restent explicites."""
    output = []
    rows = [r for r in predictions if int(r["subject_id"]) == subject]
    used = 0
    for session in audit["sessions"]:
        if session["subject_id"] != subject:
            continue
        name = session["session"]
        scores = {int(r["video_frame"]): float(r["p_close"]) for r in rows if r["session"] == name}
        stream = session["videos"]["face_camera"]
        fps, length, shift = stream["fps"], stream["frames"], stream["shift"]
        stable, episodes = set(), []
        for r in annotations:
            if r["session"] == name and r["label"] in (OPEN, CLOSED):
                a, b = int(r["start_frame"])-shift, int(r["end_frame"])-shift
                stable.update(range(a, b+1))
                if r["label"] == CLOSED:
                    episodes.append((a, b))
        grid = []
        while (i := round(len(grid)*fps/3)) < length:
            value = scores.get(i)
            if value is not None:
                if not 0 <= value <= 1 or i not in stable:
                    raise ValueError(f"Score inattendu {name}/{i}")
                used += 1
            grid.append((i, value, i in stable))
        output.append((grid, episodes, fps, length))
    if not rows or used != len(rows) or not output:
        raise ValueError("Prédictions manquantes, dupliquées ou hors grille")
    return output


def evaluate_setting(data: list, threshold: float, hold: float, rate: float) -> dict:
    stride = round(3/rate)
    if stride < 1 or abs(stride*rate-3) > 1e-8:
        raise ValueError("Cadence incompatible avec les images à 3 FPS")
    events, false, seconds = [], 0, 0.
    for grid, episodes, fps, length in data:
        samples = [(i, ("TRACKING_LOST" if stable else None) if p is None
                    else (CLOSED if p >= threshold else OPEN)) for i, p, stable in grid[::stride]]
        result = score_session(episodes, samples, fps, hold, 1/rate + 1/fps)
        events.extend(result["episodes"])
        false += len(result["unmatched_s"])
        seconds += length/fps
    return dict(threshold=threshold, hold_s=hold, fps=rate, false_alerts=false,
                false_per_hour=false*3600/seconds, overall=summarize(events),
                long=summarize([e for e in events if e["duration_s"] >= 1]))


def select(grid: list[dict]) -> dict:
    # Si la contrainte est impossible, garder le meilleur rappel et le signaler.
    return min(grid, key=lambda r: (-(r["long"]["recall"] or 0), r["false_per_hour"],
                                    -r["overall"]["hits"], r["overall"]["p95_s"]
                                    if r["overall"]["p95_s"] is not None else float("inf")))


def analyze(run: Path) -> dict:
    cfg = load(run / "protocol.json")
    annotations, audit = read(INTERIM / "intervals.csv"), load(AUDIT)
    results = []
    for subject in cfg["subjects"]:
        folder = run / f"subject_{subject}"
        groups = load(folder / "groups.json")
        if groups["test"] != [subject] or set(groups["val"]) & set(groups["test"]):
            raise ValueError("Groupes de calibration incohérents")
        val = timelines(groups["val"][0], read(folder / "val.csv"), annotations, audit)
        hp = cfg["cv"]
        grid = [evaluate_setting(val, *p) for p in product(hp["thresholds"], hp["holds_s"], hp["fps"])]
        best = select(grid)
        test = timelines(subject, read(folder / "test.csv"), annotations, audit)
        chosen = evaluate_setting(test, best["threshold"], best["hold_s"], best["fps"])
        reference = evaluate_setting(test, .5, .6, 3.)
        results.append(dict(subject=subject, validation_grid=grid, selected=best,
                            test_f1_macro=load(folder / "test.json")["overall"]["f1_macro"],
                            validation_constraint_met=best["long"]["recall"] == 1,
                            test_reference=reference, test_calibrated=chosen,
                            target_met=(chosen["long"]["recall"] == 1 and
                                        chosen["false_alerts"] < reference["false_alerts"])))
    s1 = next(r for r in results if r["subject"] == 1)
    s1_test = s1["test_calibrated"]
    report = dict(protocol="LOSO, paramètres choisis sur validation; transitions inconnues",
                  mean_subject_f1_macro=sum(r["test_f1_macro"] for r in results)/len(results),
                  subject1_vs_historical_P1=dict(reference_false_alerts=4,
                      target_met=s1_test["false_alerts"] < 4 and s1_test["long"]["recall"] == 1,
                      note="Modèles et groupes d’apprentissage différents entre P1 et P2."),
                  folds=results)
    save(run / "calibration.json", report)
    lines = ["# Calibration hors conducteur", "",
             "Référence par pli : même checkpoint, seuil 0,5, temporisation 0,60 s et 3 FPS.",
             "Rejeu sur états stables. Les transitions inconnues et pertes de suivi réinitialisent le compteur.",
             "", "| Sujet | Seuil | Tempo (s) | FPS | Fausses alertes réf. → calibré | Rappel ≥ 1 s réf. → calibré |",
             "|---|---:|---:|---:|---|---|"]
    lines.extend(summary_row(r) for r in results)
    lines += ["", f"F1-macro moyen par conducteur : {report['mean_subject_f1_macro']:.3f}.",
              f"Sujet 1 : {s1_test['false_alerts']} fausses alertes. Le rejeu P1 en comptait 4. "
              "La comparaison de calibration dans le tableau conserve le même checkpoint dans chaque pli."]
    (run / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def summary_row(r: dict) -> str:
    a, b = r["test_reference"], r["test_calibrated"]
    def recall(item: dict) -> str:
        value = item["long"]["recall"]
        return "N/A" if value is None else f"{value:.1%}"
    return (f"| {r['subject']} | {b['threshold']} | {b['hold_s']} | {b['fps']} | "
            f"{a['false_alerts']} → {b['false_alerts']} | {recall(a)} → {recall(b)} |")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    analyze(cli.parse_args().run)
