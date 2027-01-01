"""Rapport de soutenance Fay9, produit en mémoire à partir des seuls décomptes."""
from pathlib import Path
from datetime import date
from io import BytesIO
from typing import Literal

from pydantic import BaseModel, Field
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

INK = "#162B42"
MUTED = "#536980"
GREEN = "#007C70"
LIGHT = "#EDF3F8"
TYPES = {
    "closed": ("Yeux (1 s et plus)", "#7950B8"),
    "yawn": ("Bâillements", "#AA520D"),
    "nod": ("Hochements", "#2366AC"),
}


class Counts(BaseModel):
    attendus: int = Field(ge=0, le=10**8, strict=True)
    detectes: int = Field(ge=0, le=10**8, strict=True)
    fausses_alertes: int = Field(ge=0, le=10**8, strict=True)


class VideoReview(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    seconds: float = Field(gt=0, le=10**8, allow_inf_nan=False)
    profile: Literal["initial", "webcam"]
    scores: dict[Literal["closed", "yawn", "nod"], Counts]


def number(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def render_report(videos: list[VideoReview]) -> bytes:
    """Synthèse pondérée par les effectifs et la durée validée de chaque geste."""
    if not videos or any(not v.scores or any(s.detectes > s.attendus for s in v.scores.values())
                         for v in videos):
        raise ValueError("Décomptes de revue invalides.")
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=A4)
    pdf.setTitle("Fay9 | Évaluation des alertes par geste")
    pdf.setAuthor("Fay9 - Projet de fin d'année")
    width, height = A4
    left, right = 38, width - 38
    per_page = 6
    pages = 1 + (len(videos) + per_page - 1) // per_page

    def text(x, y, value, size=10, color=INK, bold=False, align="left", limit=None):
        font = "Helvetica-Bold" if bold else "Helvetica"
        value = " ".join(str(value).split())
        if limit and pdf.stringWidth(value, font, size) > limit:
            while value and pdf.stringWidth(value + "...", font, size) > limit:
                value = value[:-1]
            value += "..."
        pdf.setFillColor(HexColor(color))
        pdf.setFont(font, size)
        draw = {"left": pdf.drawString, "right": pdf.drawRightString, "center": pdf.drawCentredString}
        draw[align](x, height - y, value)

    def block(x, y, w, h, color, radius=0):
        pdf.setFillColor(HexColor(color))
        pdf.roundRect(x, height - y - h, w, h, radius, stroke=0, fill=1)

    def header(page, title, subtitle):
        block(0, 0, width, 6, GREEN)
        pdf.drawImage(str(Path(__file__).with_name("fay9.png")), left, height - 49, 35, 29, mask="auto")
        text(left + 41, 42, "Fay9", 20, GREEN, True)
        text(right, 40, "PFA    /    VIGILANCE DU CONDUCTEUR", 9, MUTED, True, "right")
        text(left, 87, title, 24, INK, True)
        text(left, 108, subtitle, 10, MUTED)
        block(left, 790, right-left, 1, LIGHT)
        text(left, 811, "Évaluation sur annotations humaines    /    " + date.today().strftime("%d/%m/%Y"), 9, MUTED)
        text(right, 811, f"{page}   /   {pages}", 9, GREEN, True, "right")

    plural = "s" if len(videos) > 1 else ""
    header(1, "Évaluation des alertes par geste",
           f"{len(videos)} vidéo{plural} avec au moins une catégorie validée en relecture.")
    totals = {}
    for key in TYPES:
        subset = [v for v in videos if key in v.scores]
        duration = sum(v.seconds for v in subset)
        counts = [v.scores[key] for v in subset]
        expected = sum(s.attendus for s in counts)
        detected = sum(s.detectes for s in counts)
        false = sum(s.fausses_alertes for s in counts)
        totals[key] = (len(subset), duration, expected, detected, false,
                       detected/expected if expected else None, false*3600/duration if duration else None)
    max_rate = max([1] + [s[6] for s in totals.values() if s[6] is not None])
    for idx, (title, note) in enumerate([
        ("Rappel", "Détectés / attendus"),
        ("Fausses alertes par heure", "Nombre sur la durée validée"),
    ]):
        y = 138 + idx * 202
        text(left, y+15, title, 15, INK, True)
        text(right, y+15, note, 10, MUTED, False, "right")
        for i, (key, (label, color)) in enumerate(TYPES.items()):
            top = y+31+i*48
            n, seconds, expected, hit, false, recall, rate = totals[key]
            value = rate if idx else recall
            cap = max_rate if idx else 1
            detail = f"{false} sur {number(seconds)} s" if idx else f"{hit} / {expected}"
            text(left, top+12, label, 10, INK, True)
            text(left, top+27, detail if n else "Aucune revue validée", 9, MUTED)
            block(176, top+10, 284, 10, LIGHT, 4)
            if value:
                w = 284*value/cap
                block(176, top+10, w, 10, color, min(4, w/2))
            display = "À valider" if not n else "N/A" if value is None else (
                number(value, 2) if idx else number(value*100)+" %")
            text(right, top+19, display, 12, color, True, "right", 88)

    text(left, 555, "Couverture par geste", 14, INK, True)
    for i, (key, (label, color)) in enumerate(TYPES.items()):
        x = left + i * 176
        n, seconds, *_ = totals[key]
        block(x, 569, 167, 55, "#F3F7FA", 6)
        text(x+10, 589, label, 10, color, True)
        text(x+10, 609, f"{n} / {len(videos)} vidéos   ·   {number(seconds)} s", 10, INK, limit=147)
    text(left, 659, "Méthode et limites", 13, INK, True)
    for i, line in enumerate([
        "Le rappel porte sur les fermetures d’au moins 1 s, tous les bâillements et tous les hochements.",
        "Chaque annotation couvre au plus un début d’alerte du même geste, début inclus et fin exclue.",
        "Une fermeture brève peut expliquer une alerte. Un cumul peut compter dans plusieurs catégories.",
        "Le taux horaire utilise la durée validée pour le geste, y compris la calibration et les pertes de suivi.",
        "Les extraits courts rendent ce taux instable. Les profils initial et webcam utilisent des règles différentes.",
        "N/A indique qu’aucun geste n’était attendu. Les catégories à valider sont exclues des calculs.",
    ]):
        text(left, 681+i*16, line, 9.6, MUTED)
    pdf.showPage()

    for start in range(0, len(videos), per_page):
        header(2+start//per_page, "Détail par vidéo",
               "FA = fausses alertes. Les durées sont celles des vidéos complètes. Les valeurs par heure sont extrapolées.")
        positions = [250, 330, 399, 451, right-4]
        for x, label in zip([left, *positions], ["Geste", "Détectés / attendus", "Manqués", "Rappel", "FA", "FA / h"]):
            text(x, 138, label, 9, MUTED, True, "left" if x == left else "right")
        for i, video in enumerate(videos[start:start+per_page]):
            y = 150 + 104*i
            block(left, y, right-left, 24, LIGHT, 4)
            text(left+7, y+16, f"{start+i+1:02d}   {video.name}", 10, INK, True, limit=366)
            text(right-7, y+16, f"Profil {video.profile}   ·   {number(video.seconds)} s", 9, MUTED, False, "right")
            for j, (key, (label, color)) in enumerate(TYPES.items()):
                top = y + 41 + 19*j
                text(left+7, top, label, 9.5, color, True)
                s = video.scores.get(key)
                if not s:
                    text(250, top, "À valider", 9, MUTED, False, "right")
                    continue
                values = [f"{s.detectes} / {s.attendus}", s.attendus-s.detectes,
                          number(100*s.detectes/s.attendus)+" %" if s.attendus else "N/A",
                          s.fausses_alertes, number(3600*s.fausses_alertes/video.seconds, 2)]
                for x, value in zip(positions, values):
                    text(x, top, value, 9.5, INK, x == positions[2], "right", 94)
        pdf.showPage()
    pdf.save()
    return stream.getvalue()
