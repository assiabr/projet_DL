"""Partie 1, étape 3 : classification des tôles avec du deep learning (ResNet18 pré-entraîné ImageNet).

Deux variantes, comparées à la référence classique sur la MÊME validation et la MÊME métrique :
  A. « gelé »       : ResNet18 sans entraînement, ses vecteurs de sortie + un classifieur simple ;
  B. « fine-tuning » : ResNet18 entièrement ré-entraîné sur les images d'entraînement.
Les réglages (classifieur de A, meilleure époque de B) se font sur la validation. Le test n'est jamais utilisé ici.

Lancer depuis la racine du dépôt :
    uv run python projet/toles/deep_classification.py --rapide     # essai de ~1 min, pour vérifier que tout marche
    uv run python projet/toles/deep_classification.py              # vrai lancement (plusieurs minutes sur CPU)
Écrit dans projet/modeles/ (non versionné) : toles_resnet18_finetune.pt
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


def sous_ensemble(chemins, y, par_classe: int):
    """Les `par_classe` premières images de chaque type (pour l'essai rapide)."""
    idx = np.concatenate([np.flatnonzero(y == c)[:par_classe] for c in np.unique(y)])
    return [chemins[i] for i in idx], y[idx]


def main():
    rapide = "--rapide" in sys.argv
    racine = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(racine / "outils"))
    sys.path.insert(0, str(racine / "projet"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import joblib
    import tp_utils as tp
    import config
    import exploration as ex
    import reference_classique as rc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from torchvision import transforms as T

    tp.fixer_graine(config.GRAINE)
    classes = tp.NEU_CLASSES
    parties = tp.decoupage_neu(config.NEU_N_TEST_PAR_CLASSE, config.NEU_N_VAL_PAR_CLASSE, config.GRAINE)
    jeu = rc.preparer(racine / "donnees" / "NEU", parties, lambda n: tp._classe_neu(Path(n)), classes,
                      ex.lire_xml, ex.lister_fichiers)
    # le test n'est volontairement pas touché : seuls train et val sont utilisés
    ch_tr, y_tr = jeu["train"][1], jeu["train"][2]
    ch_va, y_va, ann_va = jeu["val"][1], jeu["val"][2], jeu["val"][3]
    if rapide:
        ch_tr, y_tr = sous_ensemble(ch_tr, y_tr, 10)
        print(f"Mode rapide : {len(ch_tr)} images d'entraînement, 1 époque. Les résultats ne comptent pas.")
    epoques = 1 if rapide else EPOQUES

    norm = T.Normalize(tp.MOYENNE, tp.ECART)
    t_eval = T.Compose([T.Resize((TAILLE, TAILLE)), T.ToTensor(), norm])
    t_train = T.Compose([T.Resize((TAILLE, TAILLE)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                         T.ToTensor(), norm])
    ds_va = tp.DatasetImages(ch_va, y_va, t_eval)
    resume = []

    # --- Référence classique, rappelée pour comparer sur la même validation ---------------------------
    chemin_ref = config.MODELES / "toles_reference.joblib"
    if chemin_ref.exists():
        ref = joblib.load(chemin_ref)
        X_va = rc.descripteurs(jeu["val"][1], config.CACHE / "toles_descripteurs_val.npz")
        b = rc.bilan(y_va, ref["modele"].predict(X_va), ann_va, classes)
        resume.append({"méthode": f"classique ({ref['nom']})", **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    # --- A. ResNet18 gelé + classifieur simple ---------------------------------------------------------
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
            meilleur_a = (C, b)
    C, b = meilleur_a
    print(f"A. ResNet18 gelé + régression logistique (C={C}) : F1 macro val {b['F1 macro']:.3f} "
          f"({time.time() - t0:.0f} s)")
    resume.append({"méthode": f"ResNet18 gelé + logistique C={C}",
                   **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    # --- B. ResNet18 ré-entraîné (fine-tuning) -----------------------------------------------------------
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
    config.MODELES.mkdir(parents=True, exist_ok=True)
    torch.save({"etat": etat, "classes": classes, "taille": TAILLE, "epoque": ep},
               config.MODELES / "toles_resnet18_finetune.pt")
    resume.append({"méthode": f"ResNet18 fine-tuning (époque {ep})",
                   **{k: round(b[k], 3) for k in ("précision", "F1 macro", "précision tolérante")}})

    print("\n=== Validation (120 images), mêmes images et même métrique pour toutes les méthodes ===")
    print(pd.DataFrame(resume).to_string(index=False))
    print("\nFine-tuning, rappel par type :", {k: float(v) for k, v in b["rappel par type"].items()})
    print(pd.DataFrame(confusion_matrix(y_va, pred), index=classes, columns=classes).to_string())
    if rapide:
        print("\nEssai rapide terminé : si tout s'est affiché sans erreur, relance sans --rapide.")


if __name__ == "__main__":
    main()
