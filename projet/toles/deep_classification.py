"""Partie 1, étape 3 : classification des tôles avec du deep learning (ResNet18 pré-entraîné ImageNet).

Deux variantes, comparées à la référence classique sur la MÊME validation et la MÊME métrique :
  A. « gelé »       : ResNet18 sans entraînement, ses vecteurs de sortie + un classifieur simple ;
  B. « fine-tuning » : ResNet18 entièrement ré-entraîné sur les images d'entraînement.
Les réglages (classifieur de A, meilleure époque de B) se font sur la validation.

Lancer depuis la racine du dépôt :
    uv run python projet/toles/deep_classification.py entrainer --rapide   # essai de ~1 min, rien n'est sauvegardé
    uv run python projet/toles/deep_classification.py entrainer            # vrai lancement (~10 min sur CPU)
    uv run python projet/toles/deep_classification.py evaluer              # les 3 méthodes depuis projet/sauvegardes/
    uv run python projet/toles/deep_classification.py evaluer --partie test --confirmer-test   # une seule fois
Modèles versionnés dans projet/sauvegardes/ : toles_resnet18_gele.joblib et toles_resnet18_finetune.pt
(la référence classique doit avoir été entraînée avant : reference_classique.py entrainer).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TAILLE = 160       # résolution d'entrée (les images font 200x200) : compromis vitesse / petits défauts
EPOQUES = 8
LOT = 32
LR = 3e-4
NOM_GELE = "toles_resnet18_gele.joblib"
NOM_FINETUNE = "toles_resnet18_finetune.pt"


def sous_ensemble(chemins, y, par_classe: int):
    """Les `par_classe` premières images de chaque type (pour l'essai rapide)."""
    idx = np.concatenate([np.flatnonzero(y == c)[:par_classe] for c in np.unique(y)])
    return [chemins[i] for i in idx], y[idx]


def transformation_eval():
    import tp_utils as tp
    from torchvision import transforms as T
    return T.Compose([T.Resize((TAILLE, TAILLE)), T.ToTensor(), T.Normalize(tp.MOYENNE, tp.ECART)])


# 1- Entraînement : réglages choisis sur la validation

def commande_entrainer(rapide: bool):
    import joblib
    import tp_utils as tp
    import config
    import reference_classique as rc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from torchvision import transforms as T

    tp.fixer_graine(config.GRAINE)
    classes = tp.NEU_CLASSES
    jeu = rc.charger_jeu()
    # le test n'est volontairement pas touché : seuls train et val sont utilisés
    ch_tr, y_tr = jeu["train"][1], jeu["train"][2]
    ch_va, y_va, ann_va = jeu["val"][1], jeu["val"][2], jeu["val"][3]
    if rapide:
        ch_tr, y_tr = sous_ensemble(ch_tr, y_tr, 10)
        print(f"Mode rapide : {len(ch_tr)} images d'entraînement, 1 époque. Les résultats ne comptent pas.")
    epoques = 1 if rapide else EPOQUES

    norm = T.Normalize(tp.MOYENNE, tp.ECART)
    t_eval = transformation_eval()
    t_train = T.Compose([T.Resize((TAILLE, TAILLE)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                         T.ToTensor(), norm])
    ds_va = tp.DatasetImages(ch_va, y_va, t_eval)
    resume = []

    # Référence classique, rappelée pour comparer sur la même validation
    sauvegardes = config.PROJET / "sauvegardes"
    if (sauvegardes / rc.NOM_SAUVEGARDE).exists():
        b = rc.evaluer_reference(jeu, "val")
        resume.append({"méthode": b["méthode"], **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    # A- ResNet18 gelé + classifieur simple
    t0 = time.time()
    modele = tp.charger_modele("resnet18")
    modele.fc = torch.nn.Identity()                       # on garde les 512 valeurs avant la dernière couche
    emb_tr = tp.extraire_embeddings(modele, tp.DatasetImages(ch_tr, y_tr, t_eval))
    emb_va = tp.extraire_embeddings(modele, ds_va)
    meilleur_a = None
    for C in (0.1, 1, 10):
        clf = LogisticRegression(C=C, max_iter=3000, random_state=config.GRAINE).fit(emb_tr, y_tr)
        b = rc.bilan(y_va, clf.predict(emb_va), ann_va, classes)
        if meilleur_a is None or b["F1 macro"] > meilleur_a[1]["F1 macro"]:
            meilleur_a = (C, b, clf)
    C, b, clf = meilleur_a
    if not rapide:
        sauvegardes.mkdir(exist_ok=True)
        joblib.dump({"C": C, "modele": clf, "taille": TAILLE}, sauvegardes / NOM_GELE)
    print(f"A. ResNet18 gelé + régression logistique (C={C}) : F1 macro val {b['F1 macro']:.3f} "
          f"({time.time() - t0:.0f} s)")
    resume.append({"méthode": f"ResNet18 gelé + logistique C={C}",
                   **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    # B- ResNet18 ré-entraîné (fine-tuning)
    modele = tp.charger_modele("resnet18")
    modele.fc = torch.nn.Linear(512, len(classes))
    dev = tp.appareil()
    modele = modele.to(dev)
    chargeur = torch.utils.data.DataLoader(tp.DatasetImages(ch_tr, y_tr, t_train), batch_size=LOT, shuffle=True,
                                           num_workers=0)
    opt = torch.optim.AdamW(modele.parameters(), lr=LR, weight_decay=1e-4)
    perte = torch.nn.CrossEntropyLoss()
    meilleur, etat = None, None
    print(f"\nB. Fine-tuning ResNet18, {TAILLE} px, {epoques} époque(s), appareil : {dev}")
    for ep in range(1, epoques + 1):
        t0 = time.time()
        modele.train()
        total = 0.0
        for x, y in chargeur:
            opt.zero_grad()
            l = perte(modele(x.to(dev)), y.to(dev))
            l.backward()
            opt.step()
            total += l.item() * len(y)
        pred, _ = tp.predire(modele, ds_va)
        b = rc.bilan(y_va, pred, ann_va, classes)
        if meilleur is None or b["F1 macro"] > meilleur[1]["F1 macro"]:     # à égalité, on garde l'époque la plus tôt
            meilleur = (ep, b, pred)
            etat = {k: v.detach().clone() for k, v in modele.state_dict().items()}
        print(f"  époque {ep}/{epoques} : perte {total / len(chargeur.dataset):.3f}, F1 macro val {b['F1 macro']:.3f}, "
              f"{time.time() - t0:.0f} s")
    ep, b, pred = meilleur
    if not rapide:      # l'essai rapide ne doit pas écraser les modèles retenus
        torch.save({"etat": etat, "classes": classes, "taille": TAILLE, "epoque": ep}, sauvegardes / NOM_FINETUNE)
    resume.append({"méthode": f"ResNet18 fine-tuning (époque {ep})",
                   **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    print("\n=== Validation (120 images), mêmes images et même métrique pour toutes les méthodes ===")
    print(pd.DataFrame(resume).to_string(index=False))
    print("\nFine-tuning, rappel par type :", {k: float(v) for k, v in b["rappel par type"].items()})
    print(pd.DataFrame(confusion_matrix(y_va, pred), index=classes, columns=classes).to_string())
    if rapide:
        print("\nEssai rapide terminé : si tout s'est affiché sans erreur, relance sans --rapide.")
    else:
        print(f"\nmodèles sauvegardés dans {sauvegardes}")


# 2- Évaluation des trois méthodes depuis les sauvegardes

def commande_evaluer(partie: str):
    import joblib
    import tp_utils as tp
    import config
    import reference_classique as rc
    from sklearn.metrics import confusion_matrix

    classes = tp.NEU_CLASSES
    jeu = rc.charger_jeu()
    chemins, y, annotees = jeu[partie][1], jeu[partie][2], jeu[partie][3]
    sauvegardes = config.PROJET / "sauvegardes"
    ds = tp.DatasetImages(chemins, y, transformation_eval())

    resultats = [rc.evaluer_reference(jeu, partie)]

    gele = joblib.load(sauvegardes / NOM_GELE)
    modele = tp.charger_modele("resnet18")
    modele.fc = torch.nn.Identity()
    pred = gele["modele"].predict(tp.extraire_embeddings(modele, ds))
    resultats.append({"méthode": f"ResNet18 gelé + logistique C={gele['C']}", **rc.bilan(y, pred, annotees, classes),
                      "prédictions": pred})

    fine = torch.load(sauvegardes / NOM_FINETUNE, map_location="cpu")
    modele = tp.charger_modele("resnet18")
    modele.fc = torch.nn.Linear(512, len(classes))
    modele.load_state_dict(fine["etat"])
    pred, _ = tp.predire(modele.to(tp.appareil()), ds)
    resultats.append({"méthode": f"ResNet18 fine-tuning (époque {fine['epoque']})",
                      **rc.bilan(y, pred, annotees, classes), "prédictions": pred})

    tab = pd.DataFrame([{"méthode": r["méthode"], **{k: round(r[k], 3) for k in ("précision", "F1 macro", "précision tolérante")},
                         **{f"rappel {c}": float(v) for c, v in r["rappel par type"].items()}} for r in resultats])
    pd.set_option("display.width", 250)
    print(f"=== Classification, {partie} ({len(y)} images), mêmes images et même métrique pour les 3 méthodes ===")
    print(tab.to_string(index=False))
    for r in resultats:
        print(f"\n{r['méthode']}, matrice de confusion (lignes = vrai type, colonnes = prédit) :")
        print(pd.DataFrame(confusion_matrix(y, r["prédictions"], labels=range(len(classes))),
                           index=classes, columns=classes).to_string())
    (config.PROJET / "resultats").mkdir(exist_ok=True)
    tab.to_csv(config.PROJET / "resultats" / f"classification_{partie}.csv", index=False)
    print(f"\ntableau écrit dans {config.PROJET / 'resultats' / f'classification_{partie}.csv'}")


# 3- Programme principal

def main():
    import argparse
    racine = Path(__file__).resolve().parent.parent.parent
    for chemin in (racine / "outils", racine / "projet", Path(__file__).resolve().parent):
        if str(chemin) not in sys.path:
            sys.path.insert(0, str(chemin))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = ap.add_subparsers(dest="commande", required=True)
    e = sous.add_parser("entrainer")
    e.add_argument("--rapide", action="store_true", help="essai d'une minute, rien n'est sauvegardé")
    v = sous.add_parser("evaluer")
    v.add_argument("--partie", default="val", choices=("val", "test"))
    v.add_argument("--confirmer-test", action="store_true")
    args = ap.parse_args()
    if args.commande == "entrainer":
        commande_entrainer(args.rapide)
    else:
        import localisation_commun as lc
        lc.verifier_partie(args.partie, args.confirmer_test)
        commande_evaluer(args.partie)


if __name__ == "__main__":
    main()
