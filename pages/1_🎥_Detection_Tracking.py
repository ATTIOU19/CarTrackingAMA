"""Page principale : upload d'une vidéo, tracking live et statistiques temps réel."""

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from core.detector import (  # noqa: E402
    charger_modele,
    extraire_pistes,
    noms_classes,
    suivre_frame,
)
from core.speed import (  # noqa: E402
    CalibrationEchelle,
    CalibrationHomographie,
    EstimateurVitesse,
    points_zone_par_defaut,
)
from core.stats import StatistiquesTrafic  # noqa: E402
from core.viz import dessiner_bandeau, dessiner_pistes, dessiner_zone  # noqa: E402

st.set_page_config(
    page_title="Détection & Tracking", page_icon="🎥", layout="wide"
)
st.title("🎥 Détection, suivi et vitesse")

st.session_state.setdefault("en_cours", False)
st.session_state.setdefault("resultats", None)


# --------------------------------------------------------------------------
# Modèle
# --------------------------------------------------------------------------
try:
    modele = charger_modele()
except FileNotFoundError as erreur:
    st.error(str(erreur))
    st.stop()

CLASSES = noms_classes(modele)


# --------------------------------------------------------------------------
# Vidéo
# --------------------------------------------------------------------------
fichier = st.file_uploader(
    "Vidéo à analyser", type=["mp4", "avi", "mov", "mkv", "m4v"]
)

if fichier is None:
    st.info("Dépose une vidéo de trafic pour commencer.")
    st.stop()

# La vidéo n'est réécrite sur disque que si l'upload a changé : Streamlit
# relance le script à chaque interaction, on évite de recopier à chaque fois.
signature = f"{fichier.name}:{fichier.size}"
if st.session_state.get("signature_video") != signature:
    temporaire = tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(fichier.name).suffix
    )
    temporaire.write(fichier.getbuffer())
    temporaire.close()
    st.session_state["signature_video"] = signature
    st.session_state["chemin_video"] = temporaire.name
    st.session_state["resultats"] = None
    st.session_state.pop("points_zone", None)

chemin_video = st.session_state["chemin_video"]

capture = cv2.VideoCapture(chemin_video)
if not capture.isOpened():
    st.error("Vidéo illisible. Essaie un autre format (MP4 H.264 de préférence).")
    st.stop()

fps_video = capture.get(cv2.CAP_PROP_FPS)
# Certains conteneurs renvoient 0 ou NaN : on retombe sur une valeur plausible,
# sinon tous les calculs de vitesse seraient faussés.
if not (fps_video and 1.0 <= fps_video <= 240.0):
    fps_video = 25.0

largeur = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
nb_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
if nb_frames < 0:
    nb_frames = 0  # métadonnée absente : la durée reste inconnue
ok, premiere_frame = capture.read()
capture.release()

if not ok:
    st.error("Impossible de lire la première frame de la vidéo.")
    st.stop()

duree_s = nb_frames / fps_video if nb_frames else 0.0


# --------------------------------------------------------------------------
# Paramètres
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Paramètres")

    if nb_frames:
        st.caption(
            f"{largeur}×{hauteur} · {fps_video:.1f} FPS · "
            f"{nb_frames} frames · {duree_s:.1f} s"
        )
    else:
        st.caption(
            f"{largeur}×{hauteur} · {fps_video:.1f} FPS · durée inconnue "
            "(métadonnées absentes)"
        )

    st.subheader("Détection")
    seuil_conf = st.slider("Seuil de confiance", 0.05, 0.95, 0.30, 0.05)
    classes_choisies = st.multiselect(
        "Classes suivies",
        options=list(CLASSES.keys()),
        default=list(CLASSES.keys()),
        format_func=lambda cid: CLASSES[cid],
    )
    imgsz = st.select_slider(
        "Résolution d'inférence", options=[480, 640, 960, 1280], value=640
    )
    device_choisi = st.selectbox(
        "Matériel", ["Auto", "cpu", "mps", "0"], index=0,
        help="mps = GPU Apple Silicon · 0 = premier GPU CUDA",
    )
    device = None if device_choisi == "Auto" else device_choisi

    st.subheader("Calibration de la vitesse")
    mode_calibration = st.radio(
        "Méthode",
        ["Homographie 4 points", "Échelle simple (m/pixel)"],
        help=(
            "L'homographie redresse la route en vue de dessus et corrige la "
            "perspective. L'échelle simple est plus rapide à régler mais "
            "sous-estime les véhicules éloignés."
        ),
    )

    if mode_calibration == "Homographie 4 points":
        defaut = points_zone_par_defaut(largeur, hauteur)
        st.caption(
            "Place les 4 coins sur une portion de chaussée, dans l'ordre : "
            "haut-gauche, haut-droit, bas-droit, bas-gauche."
        )
        points_zone = []
        etiquettes = ["Haut-gauche", "Haut-droit", "Bas-droit", "Bas-gauche"]
        for i, etiquette in enumerate(etiquettes):
            col_x, col_y = st.columns(2)
            x = col_x.number_input(
                f"{etiquette} X", 0, largeur, defaut[i][0], key=f"zx{i}"
            )
            y = col_y.number_input(
                f"{etiquette} Y", 0, hauteur, defaut[i][1], key=f"zy{i}"
            )
            points_zone.append((int(x), int(y)))

        largeur_reelle = st.number_input(
            "Largeur réelle de la zone (m)", 1.0, 200.0, 8.0, 0.5,
            help="Largeur de la chaussée entre les bords gauche et droit.",
        )
        longueur_reelle = st.number_input(
            "Longueur réelle de la zone (m)", 1.0, 500.0, 25.0, 0.5,
            help="Distance le long de la route entre les bords haut et bas.",
        )
        ignorer_hors_zone = st.checkbox(
            "Ignorer les véhicules hors de la zone", value=True,
            help=(
                "Hors de la zone calibrée, l'homographie extrapole et produit "
                "des vitesses peu fiables."
            ),
        )
    else:
        points_zone = []
        metres_par_pixel = st.number_input(
            "Mètres par pixel", 0.001, 1.0, 0.05, 0.005, format="%.3f",
            help="Ex. : une route de 8 m large occupant 160 px → 0.050 m/pixel.",
        )
        ignorer_hors_zone = False

    st.subheader("Lissage")
    fenetre_s = st.slider(
        "Fenêtre de calcul (s)", 0.2, 2.0, 0.5, 0.1,
        help="Fenêtre plus longue = vitesse plus stable mais moins réactive.",
    )
    vitesse_max = st.number_input(
        "Vitesse plafond crédible (km/h)", 30, 400, 200, 10,
        help="Au-delà, la mesure est considérée aberrante et ignorée.",
    )

    st.subheader("Affichage & sortie")
    cadence_affichage = st.slider(
        "Rafraîchir l'affichage toutes les N frames", 1, 10, 2,
        help="Toutes les frames sont analysées ; seul l'affichage est allégé.",
    )
    limite_s = st.number_input(
        "Limiter l'analyse (s, 0 = toute la vidéo)", 0.0, 3600.0, 0.0, 5.0,
        help=(
            "Sur CPU (cas de Streamlit Cloud), compter environ 0,2 à 0,5 s par "
            "frame : limiter la durée garde la démo réactive."
        ),
    )
    exporter_video = st.checkbox("Exporter la vidéo annotée", value=False)


# --------------------------------------------------------------------------
# Aperçu et lancement
# --------------------------------------------------------------------------
apercu = premiere_frame.copy()
if points_zone:
    dessiner_zone(apercu, points_zone)

col_apercu, col_actions = st.columns([3, 1])
with col_apercu:
    st.image(
        cv2.cvtColor(apercu, cv2.COLOR_BGR2RGB),
        caption="Première frame" + (" avec la zone de calibration" if points_zone else ""),
        use_container_width=True,
    )
with col_actions:
    st.markdown("### Analyse")
    st.write(f"Classes du modèle : **{', '.join(CLASSES.values())}**")
    lancer = st.button("▶️ Lancer l'analyse", type="primary", use_container_width=True)
    arreter = st.button("⏹️ Arrêter", use_container_width=True)

if arreter:
    st.session_state["en_cours"] = False

if lancer:
    if not classes_choisies:
        st.warning("Sélectionne au moins une classe à suivre.")
    else:
        st.session_state["en_cours"] = True


# --------------------------------------------------------------------------
# Traitement
# --------------------------------------------------------------------------
def construire_calibration():
    if mode_calibration == "Homographie 4 points":
        return CalibrationHomographie(points_zone, largeur_reelle, longueur_reelle)
    return CalibrationEchelle(metres_par_pixel)


if st.session_state["en_cours"]:
    try:
        calibration = construire_calibration()
    except Exception as erreur:  # points colinéaires, zone dégénérée…
        st.session_state["en_cours"] = False
        st.error(f"Calibration invalide : {erreur}")
        st.stop()

    # Le modèle est mis en cache entre les reruns, donc les trackers ByteTrack
    # survivent d'une analyse à l'autre. On appelle reset() sur chacun plutôt que
    # de supprimer l'attribut : Ultralytics ne réenregistrerait alors pas ses
    # callbacks en double, ce qui appliquerait la mise à jour deux fois par frame.
    predicteur = getattr(modele, "predictor", None)
    for tracker in getattr(predicteur, "trackers", None) or []:
        if hasattr(tracker, "reset"):
            tracker.reset()

    estimateur = EstimateurVitesse(
        fps=fps_video, fenetre_s=fenetre_s, vitesse_max_kmh=float(vitesse_max)
    )
    statistiques = StatistiquesTrafic(CLASSES)

    zone_polygone = (
        np.array(points_zone, dtype=np.int32) if (points_zone and ignorer_hors_zone) else None
    )

    # Sans métadonnée de durée, on ne peut pas borner à l'avance : la boucle
    # s'arrête alors sur la fin du flux et la barre de progression est masquée.
    frames_a_traiter = nb_frames if nb_frames else None
    if limite_s > 0:
        borne = int(limite_s * fps_video)
        frames_a_traiter = borne if frames_a_traiter is None else min(frames_a_traiter, borne)
    total_connu = frames_a_traiter is not None

    # Les graphiques et le tableau coûtent bien plus cher que l'image : environ
    # un rafraîchissement par seconde de vidéo suffit.
    cadence_graphes = max(cadence_affichage, int(round(fps_video)))

    zone_video = st.empty()
    zone_progression = st.progress(0.0) if total_connu else st.empty()
    zone_metriques = st.container()
    m1, m2, m3, m4, m5 = zone_metriques.columns(5)
    ph_total = m1.empty()
    ph_moyenne = m2.empty()
    ph_min = m3.empty()
    ph_max = m4.empty()
    ph_fps = m5.empty()

    col_graphe, col_tableau = st.columns([1, 1])
    ph_graphe = col_graphe.empty()
    ph_comptage = col_graphe.empty()
    ph_tableau = col_tableau.empty()

    capture = cv2.VideoCapture(chemin_video)
    ecrivain = None
    chemin_sortie = None
    if exporter_video:
        chemin_sortie = str(
            Path(tempfile.gettempdir()) / f"cartracking_{int(time.time())}.mp4"
        )
        ecrivain = cv2.VideoWriter(
            chemin_sortie,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_video,
            (largeur, hauteur),
        )

    index_frame = 0
    debut = time.time()

    try:
        while capture.isOpened():
            if total_connu and index_frame >= frames_a_traiter:
                break
            ok, frame = capture.read()
            if not ok:
                break

            resultat = suivre_frame(
                modele, frame, seuil_conf, classes_choisies, device, imgsz
            )
            pistes = extraire_pistes(resultat)

            vitesses: dict[int, float | None] = {}
            for piste in pistes:
                point = piste["point_sol"]
                if zone_polygone is not None:
                    dans_zone = cv2.pointPolygonTest(zone_polygone, point, False) >= 0
                    if not dans_zone:
                        continue
                point_monde = calibration.vers_monde(point)
                vitesse = estimateur.mettre_a_jour(
                    piste["track_id"], point_monde, index_frame
                )
                vitesses[piste["track_id"]] = vitesse
                statistiques.observer(
                    piste["track_id"], piste["class_id"], vitesse, index_frame
                )

            annotee = frame.copy()
            if points_zone:
                dessiner_zone(annotee, points_zone)
            dessiner_pistes(annotee, pistes, vitesses, CLASSES)

            resume = statistiques.resume()
            moyenne = resume["vitesse_moyenne"]
            position = (
                f"Frame {index_frame + 1}/{frames_a_traiter}"
                if total_connu
                else f"Frame {index_frame + 1}"
            )
            dessiner_bandeau(
                annotee,
                [
                    f"Vehicules: {resume['total_vehicules']}",
                    f"Vitesse moy: {moyenne:.1f} km/h" if moyenne else "Vitesse moy: --",
                    position,
                ],
            )

            if ecrivain is not None:
                ecrivain.write(annotee)

            if index_frame % 5 == 0:
                statistiques.enregistrer_instant(index_frame / fps_video)

            derniere = total_connu and index_frame + 1 >= frames_a_traiter
            if index_frame % cadence_affichage == 0 or derniere:
                zone_video.image(
                    cv2.cvtColor(annotee, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )
                if total_connu:
                    zone_progression.progress(
                        min((index_frame + 1) / frames_a_traiter, 1.0)
                    )

                ph_total.metric("Véhicules suivis", resume["total_vehicules"])
                ph_moyenne.metric(
                    "Vitesse moyenne",
                    f"{resume['vitesse_moyenne']:.1f} km/h"
                    if resume["vitesse_moyenne"] is not None
                    else "—",
                )
                ph_min.metric(
                    "Vitesse min",
                    f"{resume['vitesse_min']:.1f} km/h"
                    if resume["vitesse_min"] is not None
                    else "—",
                )
                ph_max.metric(
                    "Vitesse max",
                    f"{resume['vitesse_max']:.1f} km/h"
                    if resume["vitesse_max"] is not None
                    else "—",
                )
                ecoule = max(time.time() - debut, 1e-6)
                ph_fps.metric("Traitement", f"{(index_frame + 1) / ecoule:.1f} FPS")

                if index_frame % cadence_graphes == 0 or derniere:
                    if statistiques.historique_moyenne:
                        ph_graphe.line_chart(
                            pd.DataFrame(statistiques.historique_moyenne).set_index(
                                "temps_s"
                            ),
                            height=220,
                        )
                    if resume["comptage_par_classe"]:
                        ph_comptage.bar_chart(
                            pd.Series(resume["comptage_par_classe"], name="Véhicules"),
                            height=200,
                        )

                    visibles = {p["track_id"] for p in pistes}
                    tableau = statistiques.tableau(visibles)
                    if not tableau.empty:
                        ph_tableau.dataframe(
                            tableau.head(15),
                            use_container_width=True,
                            hide_index=True,
                        )

            index_frame += 1
    finally:
        capture.release()
        if ecrivain is not None:
            ecrivain.release()

    st.session_state["en_cours"] = False
    st.session_state["resultats"] = {
        "resume": statistiques.resume(),
        "tableau": statistiques.tableau(),
        "historique": statistiques.historique_moyenne,
        "frames": index_frame,
        "duree_traitement": time.time() - debut,
        "video_annotee": chemin_sortie if exporter_video else None,
        "mode_calibration": mode_calibration,
    }
    st.success(
        f"Analyse terminée : {index_frame} frames traitées en "
        f"{st.session_state['resultats']['duree_traitement']:.1f} s."
    )


# --------------------------------------------------------------------------
# Résultats persistants
# --------------------------------------------------------------------------
resultats = st.session_state.get("resultats")
if resultats and not st.session_state["en_cours"]:
    st.divider()
    st.subheader("📊 Bilan de la dernière analyse")
    resume = resultats["resume"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Véhicules uniques", resume["total_vehicules"])
    c2.metric(
        "Vitesse moyenne",
        f"{resume['vitesse_moyenne']:.1f} km/h"
        if resume["vitesse_moyenne"] is not None
        else "—",
    )
    c3.metric(
        "Vitesse min",
        f"{resume['vitesse_min']:.1f} km/h"
        if resume["vitesse_min"] is not None
        else "—",
    )
    c4.metric(
        "Vitesse max",
        f"{resume['vitesse_max']:.1f} km/h"
        if resume["vitesse_max"] is not None
        else "—",
    )

    st.caption(
        f"Calibration : {resultats['mode_calibration']} · "
        f"{resume['nb_mesures']} véhicules avec vitesse mesurée"
    )

    tableau = resultats["tableau"]
    if not tableau.empty:
        st.dataframe(tableau, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Télécharger les statistiques (CSV)",
            tableau.to_csv(index=False).encode("utf-8"),
            file_name="statistiques_vehicules.csv",
            mime="text/csv",
        )

    chemin_sortie = resultats.get("video_annotee")
    if chemin_sortie and Path(chemin_sortie).exists():
        with open(chemin_sortie, "rb") as flux:
            st.download_button(
                "⬇️ Télécharger la vidéo annotée",
                flux.read(),
                file_name="video_annotee.mp4",
                mime="video/mp4",
            )
