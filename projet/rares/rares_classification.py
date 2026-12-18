"""Partie 2, classification : SVM et ResNet18 gelé quand le type rare n'a plus que 15 images d'entraînement.

    uv run python projet/rares/rares_classification.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import rares_commun as rc_rares

TIRAGES = [0, 1, 2, 3, 4]
TAILLE_RESNET = 160
SITUATIONS = [  # (nom, réduit, pondération, augmentation)
    ("complet", False, False, False),
    ("réduit", True, False, False),
    ("réduit + pondération", True, True, False),
    ("réduit + augmentation", True, False, True),
    ("réduit + augmentation + pondération", True, True, True),
]
TRANSFORMATIONS = [Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
                   Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
                   Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE]


# 1- Caractéristiques des images (mises en cache dans projet/cache/)

def versions_tournees(chemin) -> list:
    image = Image.open(chemin).convert("RGB")
    return [image.transpose(t) for t in TRANSFORMATIONS]


def resnet_gele():
    import torch
    import tp_utils as tp
    modele = tp.charger_modele("resnet18")
    modele.fc = torch.nn.Identity()
    return modele


def embeddings(modele, images) -> np.ndarray:
    import torch
    import tp_utils as tp
    from torchvision import transforms as T
    transfo = T.Compose([T.Resize((TAILLE_RESNET, TAILLE_RESNET)), T.ToTensor(), T.Normalize(tp.MOYENNE, tp.ECART)])
    with torch.no_grad():
        return tp.extraire_embeddings(modele, tp.DatasetImages(images, [0] * len(images), transfo))


def avec_cache(fichier: Path, noms: list, calcul):
    if fichier.exists():
        d = np.load(fichier, allow_pickle=False)
        if list(d["noms"]) == list(noms):
            return d["X"]
    X = calcul()
    fichier.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fichier, X=X, noms=np.array(noms))
    return X


def caracteristiques(jeu: dict, partie: str, noms_rares_train: list) -> dict:
    import config
    import reference_classique as rc
    modele = resnet_gele()
    sortie = {}
    for p in ("train", partie):
        noms, chemins = jeu[p][0], jeu[p][1]
        sortie[("classique", p)] = rc.descripteurs(chemins, config.CACHE / f"toles_descripteurs_{p}.npz")
        sortie[("resnet", p)] = avec_cache(config.CACHE / f"rares_resnet_{p}.npz", noms,
                                           lambda: embeddings(modele, chemins))
    # versions tournées de toutes les images rares d'entraînement, chaque tirage pioche dedans
    chemins_rares = dict(zip(jeu["train"][0], jeu["train"][1]))
    tournees = [v for nom in noms_rares_train for v in versions_tournees(chemins_rares[nom])]
    noms_tournes = [f"{nom}_{k}" for nom in noms_rares_train for k in range(len(TRANSFORMATIONS))]
    n, k = len(noms_rares_train), len(TRANSFORMATIONS)
    Xc = avec_cache(config.CACHE / "rares_tournees_classique.npz", noms_tournes,
                    lambda: np.stack([rc.extraire(im) for im in tournees]))
    Xr = avec_cache(config.CACHE / "rares_tournees_resnet.npz", noms_tournes, lambda: embeddings(modele, tournees))
    sortie[("classique", "tournees")] = Xc.reshape(n, k, -1)
    sortie[("resnet", "tournees")] = Xr.reshape(n, k, -1)
    return sortie


# 2- Entraînement et mesures

def nouveau_classifieur(famille: str, ponderation: bool, graine: int):
    poids = "balanced" if ponderation else None
    if famille == "classique":
        return make_pipeline(StandardScaler(), SVC(C=1, gamma=0.001, class_weight=poids, random_state=graine))
    # comme en partie 1 : pas de StandardScaler pour ResNet gelé
    return LogisticRegression(C=1, max_iter=3000, class_weight=poids, random_state=graine)


def jeu_entrainement(X_train, y_train, garde, X_tournees, indices_rares_gardes, indice_type, augmentation):
    X, y = X_train[garde], y_train[garde]
    if augmentation:
        ajout = X_tournees[indices_rares_gardes].reshape(-1, X_train.shape[1])
        X = np.vstack([X, ajout])
        y = np.concatenate([y, np.full(len(ajout), indice_type)])
    return X, y


def mesurer(y_vrai, y_pred, indice_type) -> dict:
    vrai_rare, pred_rare = y_vrai == indice_type, y_pred == indice_type
    autres = [c for c in np.unique(y_vrai) if c != indice_type]
    return {
        "rappel du type rare": float((pred_rare & vrai_rare).sum() / vrai_rare.sum()),
        "précision du type rare": float((pred_rare & vrai_rare).sum() / max(1, pred_rare.sum())),
        "F1 macro": float(f1_score(y_vrai, y_pred, average="macro")),
        "rappel moyen des autres types": float(np.mean([(y_pred[y_vrai == c] == c).mean() for c in autres])),
    }


def experiences(carac: dict, jeu: dict, partie: str, parties: dict, type_choisi: str, indice_type: int,
                classe_de, noms_rares_train: list) -> pd.DataFrame:
    import config
    noms_train, y_train = jeu["train"][0], jeu["train"][2]
    y_eval = jeu[partie][2]
    lignes = []
    for famille in ("classique", "resnet"):
        X_train, X_eval = carac[(famille, "train")], carac[(famille, partie)]
        X_tournees = carac[(famille, "tournees")]
        for nom_sit, reduit, ponderation, augmentation in SITUATIONS:
            for tirage in (TIRAGES if reduit else [None]):
                if reduit:
                    gardees = rc_rares.parties_reduites(parties, type_choisi, config.N_IMAGES_RARE, tirage, classe_de)
                    garde = np.array([n in gardees for n in noms_train])
                else:
                    garde = np.ones(len(noms_train), dtype=bool)
                rares_gardes = [i for i, n in enumerate(noms_rares_train) if garde[noms_train.index(n)]]
                X, y = jeu_entrainement(X_train, y_train, garde, X_tournees, rares_gardes, indice_type, augmentation)
                modele = nouveau_classifieur(famille, ponderation, config.GRAINE).fit(X, y)
                m = mesurer(y_eval, modele.predict(X_eval), indice_type)
                lignes.append({"classifieur": famille, "situation": nom_sit, "tirage": tirage,
                               "images rares en entraînement": int((garde & (y_train == indice_type)).sum()),
                               **m})
        print(f"  {famille} : fait")
    return pd.DataFrame(lignes)


def resume(tirages: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for famille, groupe in tirages.groupby("classifieur", sort=False):
        moy = groupe.groupby("situation", sort=False)["rappel du type rare"].mean()
        for nom_sit, g in groupe.groupby("situation", sort=False):
            ligne = {"classifieur": "référence sans DL (SVM)" if famille == "classique" else "ResNet18 gelé",
                     "situation": nom_sit, "tirages": len(g)}
            for col in ("rappel du type rare", "précision du type rare", "F1 macro", "rappel moyen des autres types"):
                ligne[col] = rc_rares.moyenne_ecart(g[col])
            if nom_sit.startswith("réduit +"):
                ligne["part de la perte récupérée"] = round(rc_rares.part_recuperee(
                    moy["complet"], moy["réduit"], moy[nom_sit]), 2)
            lignes.append(ligne)
    return pd.DataFrame(lignes)


# 3- Programme principal

def main():
    import config
    import exploration as ex
    import localisation_commun as lc
    import reference_classique as rc
    import tp_utils as tp

    parser = argparse.ArgumentParser()
    parser.add_argument("--partie", default="val")
    parser.add_argument("--confirmer-test", action="store_true")
    args = parser.parse_args()
    lc.verifier_partie(args.partie, args.confirmer_test)
    tp.fixer_graine(config.GRAINE)

    type_choisi = rc_rares.type_rare()
    classes = tp.NEU_CLASSES
    classe_de = lambda nom: tp._classe_neu(Path(nom))  # noqa: E731
    parties = lc.parties_communes()
    jeu = rc.preparer(config.DONNEES / "NEU", parties, classe_de, classes, ex.lire_xml, ex.lister_fichiers)

    annotations = {n: [b["classe"] for b in ex.lire_xml(x)] for n, x in ex.lister_fichiers(config.DONNEES / "NEU")[1].items()}
    caches = rc_rares.verifier_type_isole(annotations, type_choisi, classe_de)
    print(f"type rare : {type_choisi} ; boîtes de ce type dans des images d'autres types : {caches}")

    indice_type = classes.index(type_choisi)
    noms_rares_train = [n for n, y in zip(jeu["train"][0], jeu["train"][2]) if y == indice_type]
    print(f"{len(noms_rares_train)} images {type_choisi} en entraînement, réduites à {config.N_IMAGES_RARE} "
          f"sur {len(TIRAGES)} tirages ; évaluation sur : {args.partie} ({(jeu[args.partie][2] == indice_type).sum()} "
          f"images {type_choisi})")

    print("calcul des caractéristiques (mises en cache la première fois)...")
    carac = caracteristiques(jeu, args.partie, noms_rares_train)
    print("entraînements :")
    tirages = experiences(carac, jeu, args.partie, parties, type_choisi, indice_type, classe_de, noms_rares_train)
    tab = resume(tirages)

    pd.set_option("display.width", 250)
    print(f"\n=== {type_choisi}, {args.partie} : moyenne ± écart-type sur les tirages ===")
    print(tab.to_string(index=False))
    rc_rares.RESULTATS.mkdir(exist_ok=True)
    tab.to_csv(rc_rares.RESULTATS / f"rares_classification_{args.partie}.csv", index=False)
    tirages.round(4).to_csv(rc_rares.RESULTATS / f"rares_classification_tirages_{args.partie}.csv", index=False)
    print(f"\ntableaux écrits dans {rc_rares.RESULTATS}")


if __name__ == "__main__":
    main()
