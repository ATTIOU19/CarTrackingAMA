# CarTracking

Application Streamlit de **détection**, **suivi multi-objets** et **estimation de
vitesse** de véhicules, à partir d'un modèle YOLO entraîné sur mesure (`best.pt`)
et du tracker **ByteTrack**.

## Lancement

```bash
.venv/bin/python -m streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

Si l'environnement n'existe pas encore :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Pages

| Page | Contenu |
|---|---|
| **Accueil** (`app.py`) | présentation et chaîne de traitement |
| **🎥 Détection & Tracking** | upload vidéo, suivi live, statistiques temps réel |
| **📄 Article** | `Mini_Article_Groupe_6_3.pdf` intégré et téléchargeable |
| **ℹ️ À propos** | classes du modèle, méthodologie, limites |

## Utilisation

1. Déposer une vidéo (MP4 / AVI / MOV / MKV).
2. Régler la **calibration** dans la barre latérale :
   - **Homographie 4 points** — placer les 4 coins sur une portion de chaussée
     (haut-gauche, haut-droit, bas-droit, bas-gauche) et saisir ses dimensions
     réelles en mètres. La zone se visualise sur l'aperçu de la première frame.
   - **Échelle simple** — un seul facteur m/pixel, plus rapide mais sans
     correction de perspective.
3. Cliquer sur **Lancer l'analyse**. Le flux annoté et les statistiques se
   mettent à jour pendant le traitement.
4. En fin d'analyse : export CSV des vitesses et, si l'option est cochée,
   téléchargement de la vidéo annotée.

## Structure

```
app.py                             page d'accueil
pages/1_🎥_Detection_Tracking.py    upload, tracking live, stats
pages/2_📄_Article.py               PDF de l'article
pages/3_ℹ️_A_propos.py              modèle et méthodologie
core/detector.py                   chargement YOLO + model.track ByteTrack
core/speed.py                      calibrations et estimateur de vitesse
core/stats.py                      agrégation des statistiques
core/viz.py                        annotation des frames
bytetrack.yaml                     configuration du tracker
best.pt                            poids YOLO entraînés
```

## Notes techniques

- Le pas de temps vient du **FPS de la vidéo**, pas de l'horloge : la vitesse
  reste correcte même si le traitement est plus lent que le temps réel.
- Le point de mesure est le **milieu du bord bas** de la boîte englobante, seul
  point appartenant au plan de la chaussée.
- Les classes détectables sont lues **directement depuis `best.pt`** : aucune
  liste n'est codée en dur.
