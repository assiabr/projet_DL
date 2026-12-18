"""Configuration unique du projet : graine, chemins, hypothèses de coût.

Tout ce qui est un choix (et pas un calcul) vit ici, pour que le rapport puisse
citer ces valeurs et que le pipeline les relise à chaque exécution.
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent      # racine du dépôt du groupe
PROJET = RACINE / "projet"
DONNEES = RACINE / "donnees"                          # NEU-DET dans donnees/NEU/, SKAB téléchargé par tp.charger_skab()
SORTIES = PROJET / "sorties"                          # non versionné
MODELES = PROJET / "modeles"                          # non versionné
CACHE = PROJET / "cache"                              # non versionné

GRAINE = 0

# Découpage NEU-DET : on garde les valeurs par défaut de tp.decoupage_neu() pour tout le projet.
# Ne pas les changer en cours de route : le test doit rester le même pour toutes les méthodes.
NEU_N_TEST_PAR_CLASSE = 100
NEU_N_VAL_PAR_CLASSE = 20

# Défauts rares (partie 2) : à choisir ensemble, avec une justification pour le rapport.
# crazing : c'est une fissuration (défaut grave à laisser passer), c'est déjà le point faible de YOLO, et il
# n'apparaît jamais comme défaut secondaire dans les images des autres types, donc la réduction est propre.
DEFAUT_RARE = "crazing"
N_IMAGES_RARE = 15            # le sujet dit « environ 15 »

# Hypothèses de coût, fixées par le groupe le 18/12 (raisonnement ci-dessous, ce ne sont pas des chiffres de
# l'usine). Unité : euros. Hypothèse commune : la ligne produit pour 2 000 € par heure.
# Dans les deux cas, un oubli vaut 20 fausses alertes : c'est ce rapport qui fixe les seuils.
COUTS = {
    # Tôles (parties 1 et 2), comptés par défaut (boîte) et non par tôle, comme dans localisation_commun.py.
    # Défaut non détecté : tôle défectueuse livrée (retour client, remplacement, transport, pénalité).
    # Fausse alerte : un opérateur revérifie la tôle, la ligne ralentit ~1 min (2 000 €/h / 60) plus son temps.
    # Limite : même coût pour tous les types, alors qu'une fissure (crazing) coûte sans doute plus qu'une rayure.
    "toles": {
        "defaut_non_detecte": 1_000,    # par défaut manqué
        "fausse_alerte": 50,            # par alerte à tort
    },
    # Pompes (partie 3). Panne non anticipée : arrêt de ligne ~4 h (4 x 2 000 €) et réparation (~2 000 €).
    # Fausse alerte : contrôle SANS arrêt de ligne (pompe de secours ou vérification en marche) : ~1 h de
    # technicien et son déplacement. Retard : chaque heure de retard aggrave l'usure avant l'arrêt.
    "pompes": {
        "panne_non_detectee": 10_000,   # par épisode d'anomalie manqué
        "fausse_alerte": 500,           # par intervention inutile
        "retard_par_heure": 5_000,      # surcoût par heure de retard de détection
    },
}


def verifier_couts() -> None:
    manquants = [f"{b}.{k}" for b, d in COUTS.items() for k, v in d.items() if v is None]
    if manquants:
        raise ValueError("Hypothèses de coût non définies : " + ", ".join(manquants))
