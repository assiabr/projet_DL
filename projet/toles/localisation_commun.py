"""Partie 1, étape 4 : outils communs à toutes les méthodes de localisation des défauts.

Toutes les méthodes (référence sans deep learning, YOLO) sont mesurées par les fonctions de ce module, sur les
mêmes images et avec les mêmes règles. Rien ici n'entraîne de modèle.

Règles de mesure, fixées avant de regarder les résultats :
- une boîte prédite est correcte si son IoU avec une boîte annotée encore libre atteint IOU_CORRECT (0,3) ;
  les défauts NEU-DET ont des contours flous, deux annotateurs ne les placeraient pas au pixel près
  (même choix qu'à l'étape 11 du TD 2). Le seuil classique de 0,5 est aussi rapporté (IOU_STRICT) ;
- chaque boîte annotée ne peut valider qu'une seule prédiction (appariement glouton, par score décroissant) ;
- « sans classe » : on ne regarde que la position (la référence ne sait pas nommer un défaut) ;
  « avec classe » : la prédiction doit en plus avoir le bon type.
"""
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent.parent
for _chemin in (RACINE / "outils", RACINE / "projet", Path(__file__).resolve().parent):
    if str(_chemin) not in sys.path:
        sys.path.insert(0, str(_chemin))

import config  # noqa: E402
import exploration as ex  # noqa: E402

IOU_CORRECT = 0.3
IOU_STRICT = 0.5
SAUVEGARDES = config.PROJET / "sauvegardes"     # versionné : poids et réglages retenus
RESULTATS = config.PROJET / "resultats"         # versionné : tableaux produits par les scripts

# Tranches de taille des défauts annotés, en part de l'aire de l'image (les petits défauts sont le point faible
# attendu : la médiane d'une inclusion est à 4 % de l'image).
TRANCHES_TAILLE = [(0.0, 0.02, "petit (< 2 %)"), (0.02, 0.10, "moyen (2 à 10 %)"), (0.10, 1.01, "grand (> 10 %)")]


def parties_communes() -> dict:
    """Le découpage commun du projet : {nom d'image: 'train' | 'val' | 'test'}."""
    import tp_utils as tp
    return tp.decoupage_neu(config.NEU_N_TEST_PAR_CLASSE, config.NEU_N_VAL_PAR_CLASSE, config.GRAINE)


def verites(partie: str, parties: dict | None = None) -> dict:
    """Boîtes annotées d'une partie, lues dans les .xml d'origine.

    Renvoie {nom: {"chemin": Path, "boites": (n, 4) [x1, y1, x2, y2] en pixels, "classes": (n,) indices}}.
    """
    import tp_utils as tp
    parties = parties if parties is not None else parties_communes()
    images, xmls = ex.lister_fichiers(config.DONNEES / "NEU")
    sortie = {}
    for nom in sorted(n for n, p in parties.items() if p == partie):
        boites = ex.lire_xml(xmls[nom]) if nom in xmls else []
        sortie[nom] = {
            "chemin": images[nom],
            "boites": np.array([[b["xmin"], b["ymin"], b["xmax"], b["ymax"]] for b in boites], dtype=np.float32
                               ).reshape(-1, 4),
            "classes": np.array([tp.NEU_CLASSES.index(b["classe"]) for b in boites], dtype=int),
        }
    return sortie


def iou_matrice(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre chaque boîte de a (n, 4) et chaque boîte de b (m, 4), au format [x1, y1, x2, y2]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aire_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    aire_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aire_a[:, None] + aire_b[None, :] - inter + 1e-9)


def apparier(pred: dict, verite: dict, seuil_iou: float, avec_classe: bool) -> tuple[np.ndarray, np.ndarray]:
    """Appariement glouton d'une image : (prédiction correcte ? (n,), boîte annotée trouvée ? (m,)).

    pred : {"boites": (n, 4), "scores": (n,), "classes": (n,)} ; verite : {"boites": (m, 4), "classes": (m,)}.
    Les prédictions sont parcourues par score décroissant ; chacune prend la boîte annotée libre de plus grand IoU.
    """
    n, m = len(pred["boites"]), len(verite["boites"])
    correcte, trouvee = np.zeros(n, bool), np.zeros(m, bool)
    if n == 0 or m == 0:
        return correcte, trouvee
    ious = iou_matrice(pred["boites"], verite["boites"])
    if avec_classe:
        ious = np.where(pred["classes"][:, None] == verite["classes"][None, :], ious, 0.0)
    for i in np.argsort(-pred["scores"], kind="stable"):
        candidats = np.where(trouvee, -1.0, ious[i])
        j = int(np.argmax(candidats))
        if candidats[j] >= seuil_iou:
            correcte[i], trouvee[j] = True, True
    return correcte, trouvee


def filtrer(predictions: dict, seuil_score: float) -> dict:
    """Ne garde que les boîtes dont le score atteint seuil_score."""
    sortie = {}
    for nom, p in predictions.items():
        garde = p["scores"] >= seuil_score
        sortie[nom] = {k: v[garde] for k, v in p.items()}
    return sortie


def compter(predictions: dict, verites_: dict, seuil_iou: float = IOU_CORRECT, avec_classe: bool = False) -> dict:
    """Comptage sur toutes les images : vrais positifs, fausses alertes, oublis, et détail des boîtes annotées.

    Renvoie aussi, pour chaque boîte annotée, sa classe, son aire relative et si elle a été trouvée : c'est ce qui
    sert au rappel par type et par taille.
    """
    import tp_utils as tp
    vp = fa = 0
    detail = {"classe": [], "aire": [], "trouvee": []}
    images_trouvees = 0
    for nom, v in verites_.items():
        p = predictions.get(nom, {"boites": np.zeros((0, 4)), "scores": np.zeros(0), "classes": np.zeros(0, int)})
        correcte, trouvee = apparier(p, v, seuil_iou, avec_classe)
        vp += int(correcte.sum())
        fa += int((~correcte).sum())
        images_trouvees += int(trouvee.any())
        cote = 200.0 * 200.0
        aires = (v["boites"][:, 2] - v["boites"][:, 0]) * (v["boites"][:, 3] - v["boites"][:, 1]) / cote
        detail["classe"] += [tp.NEU_CLASSES[c] for c in v["classes"]]
        detail["aire"] += aires.tolist()
        detail["trouvee"] += trouvee.tolist()
    n_verites = len(detail["trouvee"])
    return {"vp": vp, "fa": fa, "oublis": n_verites - int(np.sum(detail["trouvee"])), "n_verites": n_verites,
            "n_images": len(verites_), "images_trouvees": images_trouvees, "detail": detail}


def scores(c: dict) -> dict:
    """Précision, rappel, F1 et rappel par image (part des tôles où au moins un défaut est trouvé)."""
    precision = c["vp"] / max(1, c["vp"] + c["fa"])
    rappel = c["vp"] / max(1, c["n_verites"])
    return {"précision": precision, "rappel": rappel,
            "F1": 2 * precision * rappel / max(1e-9, precision + rappel),
            "rappel par image": c["images_trouvees"] / max(1, c["n_images"])}


def rappel_par_type(c: dict) -> dict:
    """{type de défaut: part des boîtes annotées de ce type qui ont été trouvées}."""
    import tp_utils as tp
    classes, trouvees = np.array(c["detail"]["classe"]), np.array(c["detail"]["trouvee"])
    return {t: float(trouvees[classes == t].mean()) if (classes == t).any() else float("nan") for t in tp.NEU_CLASSES}


def rappel_par_taille(c: dict) -> dict:
    """{tranche de taille: (rappel, nombre de boîtes annotées)}."""
    aires, trouvees = np.array(c["detail"]["aire"]), np.array(c["detail"]["trouvee"])
    sortie = {}
    for bas, haut, nom in TRANCHES_TAILLE:
        dans = (aires >= bas) & (aires < haut)
        sortie[nom] = (float(trouvees[dans].mean()) if dans.any() else float("nan"), int(dans.sum()))
    return sortie


def couts_toles() -> dict | None:
    """Les hypothèses de coût des tôles si le groupe les a fixées dans config.py, sinon None."""
    c = config.COUTS["toles"]
    if c["defaut_non_detecte"] is None or c["fausse_alerte"] is None:
        return None
    return c


def choisir_seuil(predictions: dict, verites_: dict, grille=None) -> tuple[float, str, list]:
    """Seuil de confiance choisi sur la partie fournie (la validation), sans classe, à IOU_CORRECT.

    Si les coûts des tôles sont fixés dans config.py, on minimise
        coût = coût d'un défaut non détecté x oublis + coût d'une fausse alerte x fausses alertes ;
    sinon on prend le meilleur F1, et le critère est signalé comme provisoire.
    Renvoie (seuil, critère, tableau de tous les seuils essayés).
    """
    grille = grille if grille is not None else [round(0.05 * k, 2) for k in range(1, 20)]
    couts = couts_toles()
    lignes = []
    for s in grille:
        c = compter(filtrer(predictions, s), verites_)
        sc = scores(c)
        ligne = {"seuil": s, "vp": c["vp"], "fausses alertes": c["fa"], "oublis": c["oublis"],
                 "précision": round(sc["précision"], 3), "rappel": round(sc["rappel"], 3), "F1": round(sc["F1"], 3)}
        if couts:
            ligne["coût"] = couts["defaut_non_detecte"] * c["oublis"] + couts["fausse_alerte"] * c["fa"]
        lignes.append(ligne)
    if couts:
        meilleure = min(lignes, key=lambda e: (e["coût"], -e["seuil"]))
        critere = "coût minimal (hypothèses de config.COUTS)"
    else:
        meilleure = max(lignes, key=lambda e: (e["F1"], e["seuil"]))
        critere = "meilleur F1 (PROVISOIRE : config.COUTS n'est pas rempli)"
    return meilleure["seuil"], critere, lignes


def verifier_partie(partie: str, confirmer_test: bool) -> None:
    """Le test ne sert qu'une fois, à la fin : on refuse de le lire sans confirmation explicite."""
    if partie not in ("val", "test"):
        raise ValueError("partie : 'val' ou 'test'")
    if partie == "test" and not confirmer_test:
        raise SystemExit("Le test ne s'évalue qu'une seule fois, réglages gelés. "
                         "Ajoutez --confirmer-test si c'est bien l'évaluation finale.")
