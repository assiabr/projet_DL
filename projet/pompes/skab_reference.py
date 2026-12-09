"""SKAB (pompes) : découpage temporel et référence sans deep learning.

Constats sur les données (34 séries étiquetées, 1 mesure par seconde) :
- chaque série contient UN seul épisode d'anomalie, précédé d'environ 570 s de fonctionnement normal ;
- les séries ont été enregistrées à des dates différentes (8 fév., 1er mars, 9 mars 2020).

Découpage : on trie les séries par date de début, puis on coupe dans l'ordre du temps
(les plus anciennes en entraînement, les plus récentes en test). Aucune série n'est
coupée en deux, et aucune moyenne, écart-type ou seuil n'est calculé hors de l'entraînement.

Décalage constaté : le fonctionnement normal du 9 mars est décalé de 1,1 à 1,9 écart-type (température,
accéléromètres, courant, débit) par rapport aux 8 fév. et 1er mars. Les régimes sont mélangés en entraînement.

Ce module n'évalue que l'entraînement et la validation. Le test sera évalué une seule fois,
à la fin, par le pipeline final, une fois les réglages gelés.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

CAPTEURS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
            "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
N_TRAIN, N_VAL = 20, 7        # le reste (7 séries) est le test
LISSAGE = 10                  # moyenne glissante du score, en secondes
QUANTILE_ALERTE = 0.99        # seuil provisoire : quantile des scores normaux d'entraînement


def series_chronologiques(skab: dict) -> list:
    """[(date_debut, nom, dataframe)] pour les 34 séries étiquetées, triées par date de début."""
    series = []
    for groupe in ("valve1", "valve2", "other"):
        decalage = 1 if groupe == "other" else 0     # les fichiers other/ sont numérotés à partir de 1
        for i, df in enumerate(skab[groupe]):
            series.append((df["datetime"].min(), f"{groupe}/{i + decalage}", df))
    series.sort(key=lambda t: t[0])
    return series


def decouper(skab: dict, n_train: int = N_TRAIN, n_val: int = N_VAL):
    s = series_chronologiques(skab)
    return s[:n_train], s[n_train:n_train + n_val], s[n_train + n_val:]


def blocs_normaux_train(train: list, sans_anomalie: pd.DataFrame | None) -> list:
    """Un bloc de mesures normales par série d'entraînement : avant le début de l'anomalie ; plus la série sans anomalie."""
    blocs = []
    for _, _, df in train:
        a = df["anomaly"].values
        debut = int(a.argmax()) if a.any() else len(df)
        blocs.append(df[CAPTEURS].values[:debut])
    if sans_anomalie is not None:
        blocs.append(sans_anomalie[CAPTEURS].values)
    return blocs


class Reference:
    """Trois détecteurs classiques, ajustés sur les mesures normales d'entraînement uniquement.

    recentrer_k : si renseigné, chaque série est recentrée sur la moyenne de ses k premières secondes
    (calibration au démarrage de la pompe), ce qui suppose que ces secondes sont normales.
    """

    def __init__(self, blocs: list, graine: int = 0, recentrer_k: int | None = None):
        self.k = recentrer_k
        centres = [self._centrer(b) for b in blocs]
        normales = np.vstack(centres)
        self.moy, self.std = normales.mean(0), normales.std(0) + 1e-9
        z = self._z(normales)
        self.pca = PCA(0.9, random_state=graine).fit(z)
        self.iforest = IsolationForest(n_estimators=200, random_state=graine).fit(z)

    def _centrer(self, x):
        return x - x[:self.k].mean(0) if self.k else x

    def _z(self, x):
        return (x - self.moy) / self.std

    def scores(self, x: np.ndarray) -> dict:
        z = self._z(self._centrer(x))
        s = {
            "z max (capteur le plus écarté)": np.abs(z).max(1),
            "PCA (erreur de reconstruction)": ((z - self.pca.inverse_transform(self.pca.transform(z))) ** 2).mean(1),
            "Isolation Forest": -self.iforest.score_samples(z),
        }
        return {k: pd.Series(v).rolling(LISSAGE, min_periods=1).mean().values for k, v in s.items()}


def evaluer(ref: Reference, ensemble: list, seuils: dict) -> pd.DataFrame:
    """Par détecteur : précision moyenne, épisodes détectés, délai médian, fausses alertes avant l'anomalie."""
    par_methode = {}
    for _, nom, df in ensemble:
        a = df["anomaly"].values
        debut = int(a.argmax())
        for m, s in ref.scores(df[CAPTEURS].values).items():
            d = par_methode.setdefault(m, {"y": [], "s": [], "det": 0, "delais": [], "fa_serie": 0, "fa_lignes": 0,
                                           "normales": 0})
            d["y"].append(a); d["s"].append(s)
            alerte = s > seuils[m]
            d["fa_lignes"] += int(alerte[:debut].sum()); d["normales"] += debut
            d["fa_serie"] += int(alerte[:debut].any())
            apres = np.flatnonzero(alerte[debut:])
            if len(apres):
                d["det"] += 1; d["delais"].append(int(apres[0]))
    lignes = []
    for m, d in par_methode.items():
        y, s = np.concatenate(d["y"]), np.concatenate(d["s"])
        lignes.append({
            "méthode": m,
            "précision moyenne (AP)": round(float(average_precision_score(y, s)), 3),
            "épisodes détectés": f"{d['det']}/{len(ensemble)}",
            "délai médian (s)": float(np.median(d["delais"])) if d["delais"] else None,
            "séries avec fausse alerte": f"{d['fa_serie']}/{len(ensemble)}",
            "part de mesures normales en alerte": round(d["fa_lignes"] / d["normales"], 3),
        })
    return pd.DataFrame(lignes)


def seuils_depuis_train(ref: Reference, blocs: list, q: float = QUANTILE_ALERTE) -> dict:
    """Seuil provisoire par détecteur : quantile des scores sur les blocs normaux d'entraînement."""
    scores = [ref.scores(b) for b in blocs]
    return {m: float(np.quantile(np.concatenate([s[m] for s in scores]), q)) for m in scores[0]}


def main():
    # import tardif : tp_utils charge torch, inutile pour les fonctions ci-dessus
    import sys
    from pathlib import Path
    racine = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(racine / "outils"))
    import tp_utils as tp

    skab = tp.charger_skab()
    train, val, test = decouper(skab)
    print(f"{len(train)} séries d'entraînement, {len(val)} de validation, {len(test)} de test (non utilisées ici)")
    blocs = blocs_normaux_train(train, skab["anomaly-free"])
    ref = Reference(blocs)      # recentrer_k testé (30, 60, 90 s) : dégrade les résultats, donc non utilisé
    seuils = seuils_depuis_train(ref, blocs)
    print("\nValidation (seuils provisoires = quantile 99 % des scores normaux d'entraînement) :")
    print(evaluer(ref, val, seuils).to_string(index=False))


if __name__ == "__main__":
    main()
