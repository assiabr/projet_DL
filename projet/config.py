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

# Hypothèses de coût, à fixer par le groupe avec une justification (source ou raisonnement).
# Unité : euros. None = pas encore décidé ; le pipeline doit refuser de tourner tant qu'il en reste.
COUTS = {
    "toles": {
        "defaut_non_detecte": None,     # par tôle défectueuse livrée (éventuellement par type de défaut)
        "fausse_alerte": None,          # par tôle écartée ou contrôlée à tort
    },
    # Pompes (partie 3). Hypothèses : une panne non anticipée arrête la ligne environ 4 h (4 x 2 000 € de
    # production perdue) et demande une réparation (~2 000 €) ; une intervention inutile mobilise un technicien
    # et arrête la pompe environ 1 h ; chaque heure de retard aggrave l'usure avant l'arrêt. Une panne manquée
    # vaut donc 20 fausses alertes : c'est ce rapport qui fixe le seuil.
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
