"""Chargement du modèle YOLO et exécution du tracking ByteTrack."""

from pathlib import Path

import streamlit as st
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_MODELE = RACINE / "best.pt"
CONFIG_TRACKER = RACINE / "bytetrack.yaml"


@st.cache_resource(show_spinner="Chargement du modèle YOLO…")
def charger_modele(chemin: str = str(CHEMIN_MODELE)) -> YOLO:
    """Charge best.pt une seule fois par session Streamlit."""
    if not Path(chemin).exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {chemin}. Place best.pt à la racine du projet."
        )
    return YOLO(chemin)


def noms_classes(modele: YOLO) -> dict[int, str]:
    """Noms des classes réellement connues du modèle, {id: nom}."""
    return {int(k): str(v) for k, v in modele.names.items()}


def suivre_frame(
    modele: YOLO,
    frame,
    conf: float,
    classes: list[int] | None,
    device: str | None,
    imgsz: int,
):
    """Détecte puis suit les véhicules sur une frame.

    `persist=True` conserve l'état du tracker entre les appels : indispensable
    pour que les identifiants restent stables d'une frame à l'autre.
    Retourne le premier (et unique) objet Results.
    """
    resultats = modele.track(
        frame,
        persist=True,
        tracker=str(CONFIG_TRACKER),
        conf=conf,
        classes=classes if classes else None,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    return resultats[0]


def extraire_pistes(resultat) -> list[dict]:
    """Transforme un Results Ultralytics en liste de dicts exploitables.

    Les détections sans identifiant de piste (non encore confirmées par
    ByteTrack) sont ignorées : sans ID, aucune vitesse n'est calculable.
    """
    boxes = resultat.boxes
    if boxes is None or boxes.id is None:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().numpy()
    classes = boxes.cls.int().cpu().numpy()
    confs = boxes.conf.cpu().numpy()

    pistes = []
    for (x1, y1, x2, y2), track_id, cls, cf in zip(xyxy, ids, classes, confs):
        pistes.append(
            {
                "track_id": int(track_id),
                "class_id": int(cls),
                "conf": float(cf),
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                # Point de contact au sol : milieu du bord bas de la boîte.
                # C'est le seul point de la bbox qui appartient au plan de la
                # route, donc le seul valide pour la conversion en mètres.
                "point_sol": (float((x1 + x2) / 2), float(y2)),
            }
        )
    return pistes
