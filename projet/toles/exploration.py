"""Partie 1, étape 1 : explorer NEU-DET (images, annotations, découpage).

Lancer depuis la racine du dépôt :  uv run python projet/toles/exploration.py
Ne lit que des fichiers et le découpage commun ; n'entraîne rien et ne mesure aucun modèle.
Écrit dans projet/sorties/ (non versionné) :
  - annotations_neu.csv : une ligne par boîte annotée (image, partie, classe, coordonnées)
  - exemples_neu.png    : 4 images d'entraînement par type de défaut, avec leurs boîtes
"""
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

EXT_IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}


def lister_fichiers(dossier: Path):
    """({nom sans extension: chemin image}, {nom sans extension: chemin xml}) pour tout le dossier, sous-dossiers compris."""
    images, xmls = {}, {}
    for p in sorted(dossier.rglob("*")):
        if p.suffix.lower() in EXT_IMAGES:
            images.setdefault(p.stem, p)
        elif p.suffix.lower() == ".xml":
            xmls.setdefault(p.stem, p)
    return images, xmls


def lire_xml(chemin: Path) -> list:
    """Boîtes d'un fichier Pascal VOC : liste de dicts {classe, xmin, ymin, xmax, ymax, largeur, hauteur}."""
    racine = ET.parse(chemin).getroot()
    w = float(racine.findtext("size/width") or 0)
    h = float(racine.findtext("size/height") or 0)
    boites = []
    for o in racine.iter("object"):
        bb = o.find("bndbox")
        boites.append({
            "classe": (o.findtext("name") or "").strip(),
            "xmin": float(bb.findtext("xmin")), "ymin": float(bb.findtext("ymin")),
            "xmax": float(bb.findtext("xmax")), "ymax": float(bb.findtext("ymax")),
            "largeur": w, "hauteur": h,
        })
    return boites


def analyser(dossier: Path, parties: dict, classe_de) -> dict:
    """Contrôles et statistiques. `parties` : {nom: 'train'|'val'|'test'} ; `classe_de(nom)` : type de défaut d'une image."""
    images, xmls = lister_fichiers(dossier)
    tailles, modes = Counter(), Counter()
    for p in images.values():
        with Image.open(p) as im:
            tailles[im.size] += 1
            modes[im.mode] += 1
    lignes = []
    for nom, x in xmls.items():
        for b in lire_xml(x):
            lignes.append({"image": nom, "partie": parties.get(nom), "type_image": classe_de(nom), **b})
    boites = pd.DataFrame(lignes)
    if len(boites):
        boites["aire_relative"] = ((boites.xmax - boites.xmin) * (boites.ymax - boites.ymin)
                                   / (boites.largeur * boites.hauteur))
    return {"images": images, "xmls": xmls, "tailles": tailles, "modes": modes, "boites": boites,
            "sans_xml": sorted(set(images) - set(xmls)), "xml_sans_image": sorted(set(xmls) - set(images)),
            "hors_decoupage": sorted(set(images) - set(parties))}


def resume(r: dict, classes: list) -> None:
    print(f"{len(r['images'])} images, {len(r['xmls'])} fichiers .xml")
    print("tailles des images :", dict(r["tailles"]), "| modes :", dict(r["modes"]))
    print(f"images sans .xml : {len(r['sans_xml'])} ; .xml sans image : {len(r['xml_sans_image'])} ; "
          f"images absentes du découpage : {len(r['hors_decoupage'])}")
    b = r["boites"]
    if not len(b):
        print("aucune boîte lue")
        return
    print(f"\n{len(b)} boîtes annotées, noms de classes dans les .xml : {sorted(b.classe.unique())}")
    inconnus = sorted(set(b.classe.unique()) - set(classes))
    if inconnus:
        print("  ATTENTION, noms absents de NEU_CLASSES :", inconnus)
    par_image = b.groupby("image").size()
    print("boîtes par image :", {int(k): int(v) for k, v in par_image.value_counts().sort_index().items()})
    desaccord = b[b.classe != b.type_image]
    print(f"boîtes dont la classe diffère du préfixe du nom de fichier : {len(desaccord)}")
    print("\npar type de défaut (aire de la boîte en part de l'image) :")
    stats = b.groupby("classe").aire_relative.describe()[["count", "mean", "min", "50%", "max"]].round(3)
    print(stats.to_string())
    print("\nboîtes par partie :", {str(k): int(v) for k, v in b.partie.value_counts(dropna=False).items()})


def grille_exemples(r: dict, parties: dict, classes: list, sortie: Path, n: int = 4) -> None:
    """Une ligne par type de défaut : n images d'entraînement avec leurs boîtes."""
    b = r["boites"]
    cote = 200
    toile = Image.new("RGB", (cote * n, cote * len(classes)), "white")
    for i, c in enumerate(classes):
        noms = sorted(nom for nom, p in parties.items() if p == "train" and nom in r["images"]
                      and (b[b.image == nom].classe.iloc[0] == c if (b.image == nom).any() else False))[:n]
        for j, nom in enumerate(noms):
            im = Image.open(r["images"][nom]).convert("RGB").resize((cote, cote))
            d = ImageDraw.Draw(im)
            for _, bx in b[b.image == nom].iterrows():
                f = cote / bx.largeur
                d.rectangle([bx.xmin * f, bx.ymin * f, bx.xmax * f, bx.ymax * f], outline="red", width=2)
            toile.paste(im, (j * cote, i * cote))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    toile.save(sortie)


def main():
    racine = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(racine / "outils"))
    sys.path.insert(0, str(racine / "projet"))
    import tp_utils as tp
    import config

    parties = tp.decoupage_neu(config.NEU_N_TEST_PAR_CLASSE, config.NEU_N_VAL_PAR_CLASSE, config.GRAINE)
    r = analyser(racine / "donnees" / "NEU", parties, lambda nom: tp._classe_neu(Path(nom)))
    resume(r, tp.NEU_CLASSES)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    r["boites"].to_csv(config.SORTIES / "annotations_neu.csv", index=False)
    grille_exemples(r, parties, tp.NEU_CLASSES, config.SORTIES / "exemples_neu.png")
    print(f"\nfichiers écrits dans {config.SORTIES}")


if __name__ == "__main__":
    main()
