"""Agrégation des statistiques de trafic en temps réel."""

from collections import defaultdict

import pandas as pd


class StatistiquesTrafic:
    """Cumule les observations pour produire les indicateurs affichés.

    Les statistiques globales (moyenne / min / max) reposent sur la vitesse
    *moyenne de chaque véhicule*, pas sur toutes les mesures instantanées :
    un véhicule visible longtemps ne pèse ainsi pas plus qu'un autre, et les
    pics de bruit sont amortis.
    """

    def __init__(self, noms_classes: dict[int, str]):
        self.noms_classes = noms_classes
        self.classe_par_piste: dict[int, int] = {}
        self.vitesses_par_piste: dict[int, list[float]] = defaultdict(list)
        self.derniere_vitesse: dict[int, float] = {}
        self.derniere_frame: dict[int, int] = {}
        self.historique_moyenne: list[dict] = []

    def observer(
        self,
        track_id: int,
        class_id: int,
        vitesse_kmh: float | None,
        index_frame: int,
    ) -> None:
        self.classe_par_piste[track_id] = class_id
        self.derniere_frame[track_id] = index_frame
        if vitesse_kmh is not None:
            self.vitesses_par_piste[track_id].append(float(vitesse_kmh))
            self.derniere_vitesse[track_id] = float(vitesse_kmh)

    def enregistrer_instant(self, temps_s: float) -> None:
        """Mémorise la vitesse moyenne courante pour le graphique temporel."""
        moyennes = self._vitesses_moyennes()
        if not moyennes:
            return
        self.historique_moyenne.append(
            {
                "temps_s": round(temps_s, 2),
                "vitesse_moyenne_kmh": sum(moyennes) / len(moyennes),
            }
        )

    def _vitesses_moyennes(self) -> list[float]:
        return [
            sum(mesures) / len(mesures)
            for mesures in self.vitesses_par_piste.values()
            if mesures
        ]

    def resume(self) -> dict:
        moyennes = self._vitesses_moyennes()
        comptage = defaultdict(int)
        for class_id in self.classe_par_piste.values():
            comptage[self.noms_classes.get(class_id, str(class_id))] += 1

        return {
            "total_vehicules": len(self.classe_par_piste),
            "comptage_par_classe": dict(sorted(comptage.items())),
            "vitesse_moyenne": sum(moyennes) / len(moyennes) if moyennes else None,
            "vitesse_min": min(moyennes) if moyennes else None,
            "vitesse_max": max(moyennes) if moyennes else None,
            "nb_mesures": len(moyennes),
        }

    def tableau(self, pistes_visibles: set[int] | None = None) -> pd.DataFrame:
        """Tableau par véhicule, trié par vitesse moyenne décroissante."""
        lignes = []
        for track_id, class_id in self.classe_par_piste.items():
            mesures = self.vitesses_par_piste.get(track_id, [])
            moyenne = sum(mesures) / len(mesures) if mesures else None
            lignes.append(
                {
                    "ID": track_id,
                    "Classe": self.noms_classes.get(class_id, str(class_id)),
                    "Vitesse actuelle (km/h)": self.derniere_vitesse.get(track_id),
                    "Vitesse moyenne (km/h)": moyenne,
                    "Vitesse max (km/h)": max(mesures) if mesures else None,
                    "Mesures": len(mesures),
                    "Visible": bool(pistes_visibles and track_id in pistes_visibles),
                }
            )

        tableau = pd.DataFrame(lignes)
        if tableau.empty:
            return tableau
        return tableau.sort_values(
            "Vitesse moyenne (km/h)", ascending=False, na_position="last"
        ).reset_index(drop=True)
