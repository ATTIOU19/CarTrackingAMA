"""Page d'accueil de l'application de suivi et d'estimation de vitesse."""

import sys
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

st.set_page_config(
    page_title="CarTracking — Détection, suivi et vitesse",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 CarTracking")
st.subheader("Détection, suivi multi-objets et estimation de vitesse des véhicules")

st.markdown(
    """
Cette application applique un modèle **YOLO** entraîné sur mesure (`best.pt`) à une
vidéo de trafic, suit chaque véhicule avec **ByteTrack**, estime sa **vitesse** et
affiche les statistiques **en temps réel** pendant le traitement.

**Chaîne de traitement**

1. **Détection** — YOLO localise les véhicules frame par frame.
2. **Suivi** — ByteTrack associe les détections entre frames et attribue un
   identifiant stable à chaque véhicule.
3. **Calibration** — le point de contact au sol de chaque véhicule est converti
   de pixels en mètres (homographie 4 points ou échelle simple).
4. **Vitesse** — distance réelle parcourue divisée par la durée, lissée sur une
   fenêtre glissante.
5. **Statistiques** — comptage par classe, vitesse moyenne, minimale et maximale.
"""
)

col_gauche, col_droite = st.columns(2)
with col_gauche:
    st.info(
        "**Pour démarrer** : ouvre la page **Détection & Tracking** dans la barre "
        "latérale, dépose une vidéo, ajuste la calibration puis lance l'analyse."
    )
with col_droite:
    st.success(
        "**Article** : la page **Article** contient le mini-article scientifique "
        "du projet, consultable et téléchargeable."
    )

st.divider()

chemin_modele = RACINE / "best.pt"
if chemin_modele.exists():
    taille_mo = chemin_modele.stat().st_size / (1024 * 1024)
    st.caption(f"Modèle détecté : `best.pt` ({taille_mo:.1f} Mo)")
else:
    st.error(
        "`best.pt` est absent de la racine du projet : la page de détection ne "
        "pourra pas fonctionner."
    )
