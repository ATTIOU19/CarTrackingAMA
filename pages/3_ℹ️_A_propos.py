"""Page À propos : modèle, méthodologie de la vitesse, limites connues."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from core.detector import charger_modele, noms_classes  # noqa: E402

st.set_page_config(page_title="À propos", page_icon="ℹ️", layout="wide")
st.title("ℹ️ Modèle et méthodologie")

st.header("Modèle de détection")
try:
    modele = charger_modele()
    classes = noms_classes(modele)
    st.success(f"`best.pt` chargé — {len(classes)} classe(s) détectable(s).")
    st.dataframe(
        pd.DataFrame(
            {"ID de classe": list(classes.keys()), "Nom": list(classes.values())}
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Ces classes sont lues directement depuis les poids : l'application "
        "s'adapte automatiquement si le modèle est réentraîné avec d'autres "
        "catégories (moto, camion, tricycle…)."
    )
except Exception as erreur:
    st.error(f"Impossible de charger le modèle : {erreur}")

st.header("Suivi multi-objets — ByteTrack")
st.markdown(
    """
ByteTrack associe les détections d'une frame à la suivante par **IoU** et
filtre de Kalman, en exploitant aussi les détections de faible confiance
lors d'une seconde passe d'association. Concrètement : un véhicule
partiellement occulté conserve son identifiant au lieu d'en recevoir un
nouveau, ce qui est indispensable pour mesurer une vitesse.

Paramètres utilisés (`bytetrack.yaml`) :

| Paramètre | Valeur | Rôle |
|---|---|---|
| `track_high_thresh` | 0.25 | seuil de la 1re association |
| `track_low_thresh` | 0.10 | récupération des détections faibles |
| `new_track_thresh` | 0.25 | création d'une nouvelle piste |
| `track_buffer` | 30 | frames de tolérance avant suppression |
| `match_thresh` | 0.80 | seuil IoU d'association |
"""
)

st.header("Estimation de la vitesse")
st.markdown(
    r"""
Pour chaque véhicule suivi, le **milieu du bord inférieur** de la boîte
englobante est utilisé comme point de mesure : c'est le seul point de la boîte
qui appartient au plan de la chaussée.

**1. Homographie 4 points (recommandée)** — les 4 coins d'une portion de route
sont mis en correspondance avec un rectangle de dimensions réelles connues
(largeur × longueur en mètres). La matrice d'homographie $H$ transforme alors
tout point image en coordonnées métriques dans une vue de dessus, ce qui
corrige la perspective.

**2. Échelle simple** — un facteur unique en m/pixel. Rapide à régler, mais la
vitesse des véhicules éloignés est sous-estimée puisque la perspective est
ignorée.

**Calcul** — sur une fenêtre glissante de durée $\Delta t$ (0,5 s par défaut) :

$$v = \frac{\lVert P_{fin} - P_{début} \rVert}{\Delta t} \times 3{,}6 \quad [\text{km/h}]$$

$\Delta t$ est déduit du **numéro de frame et du FPS de la vidéo**, jamais de
l'horloge système : la mesure reste juste même si le traitement est plus lent
que le temps réel.

Les valeurs au-delà du plafond configuré (200 km/h par défaut) sont rejetées :
elles proviennent d'un changement d'identifiant ou d'une boîte instable.
"""
)

st.header("Statistiques")
st.markdown(
    """
Les indicateurs globaux sont calculés sur la **vitesse moyenne de chaque
véhicule**, et non sur toutes les mesures instantanées : un véhicule resté
longtemps dans le champ ne pèse donc pas davantage qu'un autre.

- **Véhicules uniques** — nombre d'identifiants ByteTrack distincts
- **Comptage par classe** — répartition des véhicules par catégorie
- **Vitesse moyenne / min / max** — sur les moyennes par véhicule
"""
)

st.header("Limites connues")
st.markdown(
    """
- La précision de la vitesse dépend entièrement de la **qualité de la
  calibration** : des dimensions réelles approximatives se traduisent
  proportionnellement en erreur de vitesse.
- Une **occultation longue** peut provoquer un nouvel identifiant, donc un
  véhicule compté deux fois.
- Les véhicules **hors de la zone calibrée** sont écartés en mode homographie :
  l'extrapolation y est peu fiable.
- La vitesse suppose un **mouvement dans le plan de la chaussée** ; une route
  en forte pente introduit un biais.
"""
)

st.divider()
st.caption(
    "CarTracking — Projet d'intégration, Groupe 6. Détection YOLO (`best.pt`), "
    "suivi ByteTrack, interface Streamlit."
)
