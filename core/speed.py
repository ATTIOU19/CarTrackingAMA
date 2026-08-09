"""Calibration pixels → mètres et estimation de vitesse par piste."""

from collections import defaultdict, deque

import cv2
import numpy as np


class CalibrationEchelle:
    """Conversion naïve : un pixel vaut toujours la même distance réelle.

    Simple et instantané, mais ignore la perspective : un véhicule éloigné
    parcourt moins de pixels pour la même distance réelle, sa vitesse est
    donc sous-estimée.
    """

    nom = "Échelle simple (m/pixel)"

    def __init__(self, metres_par_pixel: float):
        self.metres_par_pixel = float(metres_par_pixel)

    def vers_monde(self, point: tuple[float, float]) -> np.ndarray:
        x, y = point
        return np.array([x * self.metres_par_pixel, y * self.metres_par_pixel])


class CalibrationHomographie:
    """Redresse une zone de la route en vue de dessus métrique.

    Les 4 points sources délimitent un quadrilatère au sol dans l'image, dans
    l'ordre : haut-gauche, haut-droit, bas-droit, bas-gauche. Ils sont mappés
    sur un rectangle de `largeur_m` × `longueur_m` exprimé en mètres, donc la
    matrice d'homographie donne directement des coordonnées métriques.
    """

    nom = "Homographie 4 points"

    def __init__(
        self,
        points_source: list[tuple[float, float]],
        largeur_m: float,
        longueur_m: float,
    ):
        if len(points_source) != 4:
            raise ValueError("L'homographie exige exactement 4 points.")
        self.points_source = np.array(points_source, dtype=np.float32)
        self.largeur_m = float(largeur_m)
        self.longueur_m = float(longueur_m)
        cible = np.array(
            [
                [0.0, 0.0],
                [self.largeur_m, 0.0],
                [self.largeur_m, self.longueur_m],
                [0.0, self.longueur_m],
            ],
            dtype=np.float32,
        )
        self.matrice = cv2.getPerspectiveTransform(self.points_source, cible)

    def vers_monde(self, point: tuple[float, float]) -> np.ndarray:
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, self.matrice)
        return dst[0][0].astype(float)


def points_zone_par_defaut(largeur: int, hauteur: int) -> list[tuple[int, int]]:
    """Trapèze de route plausible, centré et occupant la moitié basse.

    Sert de point de départ à ajuster dans l'interface selon la vidéo.
    """
    return [
        (int(largeur * 0.35), int(hauteur * 0.45)),  # haut-gauche
        (int(largeur * 0.65), int(hauteur * 0.45)),  # haut-droit
        (int(largeur * 0.95), int(hauteur * 0.95)),  # bas-droit
        (int(largeur * 0.05), int(hauteur * 0.95)),  # bas-gauche
    ]


class EstimateurVitesse:
    """Vitesse instantanée par piste, à partir des positions métriques.

    Le temps est déduit du numéro de frame et du FPS de la vidéo, jamais de
    l'horloge : le résultat reste correct même si le traitement tourne plus
    lentement que le temps réel.

    La vitesse est calculée entre les deux extrémités d'une fenêtre glissante
    (~`fenetre_s` secondes), ce qui lisse le bruit de détection des bboxes.
    """

    def __init__(
        self,
        fps: float,
        fenetre_s: float = 0.5,
        min_echantillons: int = 3,
        vitesse_max_kmh: float = 250.0,
    ):
        self.fps = max(float(fps), 1.0)
        self.taille_fenetre = max(2, int(round(self.fps * fenetre_s)))
        self.min_echantillons = max(2, min(min_echantillons, self.taille_fenetre))
        self.vitesse_max_kmh = float(vitesse_max_kmh)
        self.historique = defaultdict(lambda: deque(maxlen=self.taille_fenetre))
        self.derniere_vitesse: dict[int, float] = {}

    def mettre_a_jour(
        self, track_id: int, point_monde: np.ndarray, index_frame: int
    ) -> float | None:
        """Ajoute une position et retourne la vitesse en km/h (ou None)."""
        historique = self.historique[track_id]
        historique.append((index_frame, np.asarray(point_monde, dtype=float)))

        if len(historique) < self.min_echantillons:
            return None

        frame_debut, point_debut = historique[0]
        frame_fin, point_fin = historique[-1]
        duree = (frame_fin - frame_debut) / self.fps
        if duree <= 0:
            return self.derniere_vitesse.get(track_id)

        distance = float(np.linalg.norm(point_fin - point_debut))
        kmh = distance / duree * 3.6

        # Une valeur aberrante vient d'un saut d'ID ou d'une bbox instable :
        # on conserve la dernière vitesse crédible plutôt que de polluer les stats.
        if kmh > self.vitesse_max_kmh:
            return self.derniere_vitesse.get(track_id)

        self.derniere_vitesse[track_id] = kmh
        return kmh
