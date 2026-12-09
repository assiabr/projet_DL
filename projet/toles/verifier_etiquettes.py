"""Partie 1, étape 1 (suite) : les désaccords entre le nom de fichier et la classe des boîtes .xml.

À lancer après exploration.py (il lit projet/sorties/annotations_neu.csv) :
    uv run python projet/toles/verifier_etiquettes.py
Ne modifie rien. Sert à décider de ce qu'on appelle « le type » d'une image pour la classification.
"""
import sys
from pathlib import Path

import pandas as pd

racine = Path(__file__).resolve().parent.parent.parent
chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else racine / "projet" / "sorties" / "annotations_neu.csv"
b = pd.read_csv(chemin)
b["desaccord"] = b.classe != b.type_image

par_image = b.groupby("image").agg(
    type_image=("type_image", "first"), partie=("partie", "first"),
    n_boites=("classe", "size"), n_desaccord=("desaccord", "sum"),
    classes=("classe", lambda s: sorted(set(s))),
)
par_image["aucune_boite_du_type"] = par_image.n_desaccord == par_image.n_boites
par_image["melange"] = par_image.classes.apply(len) > 1

print(f"{len(b)} boîtes, dont {int(b.desaccord.sum())} en désaccord avec le nom de fichier")
print(f"images avec au moins une boîte en désaccord : {int((par_image.n_desaccord > 0).sum())} / {len(par_image)}")
print(f"images dont aucune boîte n'est du type du nom de fichier : {int(par_image.aucune_boite_du_type.sum())}")
print(f"images dont les boîtes mélangent plusieurs classes : {int(par_image.melange.sum())}")

print("\nimages concernées, par partie (au moins un désaccord) :")
print(par_image[par_image.n_desaccord > 0].partie.value_counts().to_string())

print("\nboîtes en désaccord : type du nom de fichier (lignes) contre classe du .xml (colonnes)")
print(pd.crosstab(b[b.desaccord].type_image, b[b.desaccord].classe).to_string())

print("\nimages par type du nom de fichier, avec au moins un désaccord :")
print(par_image[par_image.n_desaccord > 0].type_image.value_counts().to_string())

exemples = par_image[par_image.aucune_boite_du_type].head(8)
if len(exemples):
    print("\nquelques images sans aucune boîte du type du nom de fichier :")
    print(exemples[["type_image", "partie", "n_boites", "classes"]].to_string())
