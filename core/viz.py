"""Annotation des frames : boîtes, identifiants, vitesses, zone de calibration."""

import cv2
import numpy as np

# Palette BGR stable : la couleur d'une classe ne change pas d'une frame à l'autre.
PALETTE = [
    (66, 135, 245),
    (46, 204, 113),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
    (52, 73, 94),
]


def couleur_classe(class_id: int) -> tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


def dessiner_zone(frame: np.ndarray, points: list[tuple[float, float]]) -> np.ndarray:
    """Superpose la zone de calibration en semi-transparent."""
    if not points:
        return frame
    polygone = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    calque = frame.copy()
    cv2.fillPoly(calque, [polygone], (255, 255, 255))
    cv2.addWeighted(calque, 0.12, frame, 0.88, 0, frame)
    cv2.polylines(frame, [polygone], True, (255, 255, 255), 2)
    return frame


def dessiner_pistes(
    frame: np.ndarray,
    pistes: list[dict],
    vitesses: dict[int, float | None],
    noms_classes: dict[int, str],
) -> np.ndarray:
    for piste in pistes:
        x1, y1, x2, y2 = (int(v) for v in piste["bbox"])
        couleur = couleur_classe(piste["class_id"])
        nom = noms_classes.get(piste["class_id"], str(piste["class_id"]))
        vitesse = vitesses.get(piste["track_id"])

        etiquette = f"#{piste['track_id']} {nom}"
        if vitesse is not None:
            etiquette += f" {vitesse:.0f} km/h"

        cv2.rectangle(frame, (x1, y1), (x2, y2), couleur, 2)

        (largeur_txt, hauteur_txt), _ = cv2.getTextSize(
            etiquette, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        # Le bandeau passe sous la boîte quand il n'y a pas la place au-dessus.
        haut_bandeau = y1 - hauteur_txt - 8
        if haut_bandeau < 0:
            haut_bandeau = y1 + 2
        cv2.rectangle(
            frame,
            (x1, haut_bandeau),
            (x1 + largeur_txt + 8, haut_bandeau + hauteur_txt + 8),
            couleur,
            -1,
        )
        cv2.putText(
            frame,
            etiquette,
            (x1 + 4, haut_bandeau + hauteur_txt + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Point de contact au sol effectivement utilisé pour la vitesse.
        cv2.circle(
            frame,
            (int(piste["point_sol"][0]), int(piste["point_sol"][1])),
            3,
            couleur,
            -1,
        )
    return frame


def dessiner_bandeau(frame: np.ndarray, lignes: list[str]) -> np.ndarray:
    """Encart d'informations en haut à gauche (utile sur la vidéo exportée)."""
    if not lignes:
        return frame
    hauteur = 22 * len(lignes) + 12
    calque = frame.copy()
    cv2.rectangle(calque, (0, 0), (330, hauteur), (0, 0, 0), -1)
    cv2.addWeighted(calque, 0.55, frame, 0.45, 0, frame)
    for i, texte in enumerate(lignes):
        cv2.putText(
            frame,
            texte,
            (10, 24 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame
