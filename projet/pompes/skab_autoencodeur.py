"""Partie 3, pompes (SKAB) : autoencodeur, comparé aux détecteurs de skab_reference.py.

L'autoencodeur apprend à reconstruire des fenêtres de fonctionnement normal. Sur une panne il reconstruit moins
bien : l'erreur de reconstruction sert de score. Même découpage et mêmes données que skab_reference.py.

Sans deux corrections, il ne fait pas mieux que le hasard (AP 0,35 en validation) :
- chaque série est recentrée sur sa première minute (l'écart entre deux journées masque la panne) ;
- l'erreur de chaque capteur est divisée par son erreur normale (sinon les capteurs bruités dominent).

Depuis la racine du dépôt :
    uv run python projet/pompes/skab_autoencodeur.py entrainer      # ~3 min sur CPU
    uv run python projet/pompes/skab_autoencodeur.py evaluer        # ~10 s, depuis les poids sauvegardés
    uv run python projet/pompes/skab_autoencodeur.py evaluer --partie test --confirmer-test   # une fois, à la fin
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

ICI = Path(__file__).resolve().parent
for chemin in (ICI.parent.parent / "outils", ICI.parent, ICI):
    sys.path.insert(0, str(chemin))

import config
import skab_reference as ref
import tp_utils as tp

RESULTATS = config.PROJET / "resultats"
POIDS = config.PROJET / "sauvegardes" / "pompes_autoencodeur.pt"
REGLAGES = config.PROJET / "sauvegardes" / "pompes_autoencodeur.json"

# Variantes comparées sur la validation. La première, sans corrections, montre pourquoi elles sont nécessaires.
VARIANTES = {
    "conv_64_brut": {"modele": "conv", "fenetre": 64, "corrections": False},
    "conv_64": {"modele": "conv", "fenetre": 64, "corrections": True},
    "dense_16": {"modele": "dense", "fenetre": 16, "corrections": True},
}
GRAINES = (0, 1, 2)
EPOQUES = 40
PATIENCE = 6          # arrêt si l'erreur sur les mesures normales de validation ne baisse plus
LOT = 128
RECENTRAGE = 60       # secondes de calibration au démarrage (la panne la plus précoce de l'entraînement : 104 s)
ECART_INTERVENTIONS = 300   # une alerte qui dure ne déclenche pas de nouvelle intervention avant 5 min


class AutoencodeurConv(nn.Module):
    """Autoencodeur convolutif du TD 3 (étape 5) : la longueur est divisée par 4, résumée en 8 canaux."""

    def __init__(self, capteurs):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(capteurs, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 8, 3, padding=1))
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, capteurs, 3, padding=1))

    def forward(self, x):                     # x : (lot, temps, capteurs)
        return self.decodeur(self.encodeur(x.transpose(1, 2))).transpose(1, 2)


class AutoencodeurDense(nn.Module):
    """Autoencodeur simple : la fenêtre entière est résumée en 4 nombres seulement.

    Ce goulot étroit oblige le modèle à apprendre les relations normales entre capteurs."""

    def __init__(self, fenetre, capteurs):
        super().__init__()
        n = fenetre * capteurs
        self.forme = (fenetre, capteurs)
        self.encodeur = nn.Sequential(nn.Flatten(), nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 4))
        self.decodeur = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.decodeur(self.encodeur(x)).view(-1, *self.forme)


def creer_modele(variante):
    if variante["modele"] == "conv":
        return AutoencodeurConv(len(ref.CAPTEURS))
    return AutoencodeurDense(variante["fenetre"], len(ref.CAPTEURS))


def debut_fin(df):
    """Début et fin de l'unique épisode d'anomalie de la série."""
    a = df["anomaly"].values
    return int(a.argmax()), len(a) - int(a[::-1].argmax())


def calculer_stats(blocs, corrections):
    """Moyenne et écart-type des mesures normales d'entraînement (après recentrage si corrections)."""
    x = np.vstack([b - b[:RECENTRAGE].mean(0) if corrections else b for b in blocs])
    return {"moyenne": x.mean(0), "ecart_type": x.std(0) + 1e-9, "corrections": corrections}


def preparer(x, stats):
    """Recentre la série sur sa première minute (si corrections), puis normalise avec les stats d'entraînement."""
    if stats["corrections"]:
        x = x - x[:RECENTRAGE].mean(0)
    return ((x - stats["moyenne"]) / stats["ecart_type"]).astype(np.float32)


def fenetres(series, taille, pas):
    """Fenêtres découpées dans chaque série séparément (aucune fenêtre à cheval sur deux séries)."""
    return np.concatenate([tp.fenetres_glissantes(s, taille, pas) for s in series if len(s) >= taille])


def entrainer_modele(variante, X_train, X_val, graine):
    """Apprend à reconstruire les fenêtres normales. On garde la meilleure époque sur les fenêtres normales
    de validation."""
    tp.fixer_graine(graine)
    modele = creer_modele(variante)
    opt = torch.optim.Adam(modele.parameters(), lr=1e-3)
    X_train, X_val = torch.as_tensor(X_train), torch.as_tensor(X_val)
    meilleure, meilleur_etat, sans_progres = float("inf"), None, 0
    for _ in range(EPOQUES):
        modele.train()
        ordre = torch.randperm(len(X_train))
        for i in range(0, len(X_train), LOT):
            lot = X_train[ordre[i:i + LOT]]
            opt.zero_grad()
            perte = ((modele(lot) - lot) ** 2).mean()
            perte.backward()
            opt.step()
        modele.eval()
        with torch.no_grad():
            erreur_val = ((modele(X_val) - X_val) ** 2).mean().item()
        if erreur_val < meilleure - 1e-5:
            meilleure, sans_progres = erreur_val, 0
            meilleur_etat = {k: v.clone() for k, v in modele.state_dict().items()}
        else:
            sans_progres += 1
            if sans_progres >= PATIENCE:
                break
    modele.load_state_dict(meilleur_etat)
    return modele.eval()


def erreurs_par_capteur(modele, x, taille):
    """Erreur de la fenêtre qui se termine à chaque seconde (on ne regarde pas le futur).
    Les premières secondes reprennent l'erreur de la première fenêtre."""
    W = torch.as_tensor(tp.fenetres_glissantes(x, taille, 1))
    with torch.no_grad():
        e = ((modele(W) - W) ** 2).mean(1).numpy()
    return np.vstack([np.repeat(e[:1], taille - 1, axis=0), e])


def calculer_poids(modele, series, taille, corrections):
    """Poids de chaque capteur : 1 / son erreur moyenne sur les mesures normales d'entraînement."""
    if not corrections:
        return np.ones(len(ref.CAPTEURS))
    e = np.vstack([erreurs_par_capteur(modele, s, taille) for s in series if len(s) >= taille])
    return 1 / e.mean(0)


def score(modele, x, taille, poids):
    """Score d'anomalie à chaque seconde, lissé comme dans skab_reference.py."""
    s = (erreurs_par_capteur(modele, x, taille) * poids).mean(1)
    return pd.Series(s).rolling(ref.LISSAGE, min_periods=1).mean().values


def couts_pompes():
    """Les coûts de config.py, ou None s'ils ne sont pas encore tous remplis."""
    c = config.COUTS["pompes"]
    return c if all(v is not None for v in c.values()) else None


def analyser_serie(s, df, seuil, couts):
    """Détection, délai, fausses alertes (avant la panne) et coût sur une série.
    Les alertes après la fin de la panne ne sont pas comptées."""
    debut, fin = debut_fin(df)
    alerte = s > seuil
    pendant = np.flatnonzero(alerte[debut:fin])
    fausses, derniere = 0, -ECART_INTERVENTIONS
    for t in np.flatnonzero(alerte[:debut]):
        if t - derniere >= ECART_INTERVENTIONS:
            fausses, derniere = fausses + 1, t
    r = {"détecté": len(pendant) > 0, "délai (s)": int(pendant[0]) if len(pendant) else None,
         "fausses alertes": fausses}
    if couts:
        if r["détecté"]:
            cout_panne = r["délai (s)"] / 3600 * couts["retard_par_heure"]
        else:
            cout_panne = couts["panne_non_detectee"]
        r["coût (€)"] = round(fausses * couts["fausse_alerte"] + cout_panne)
    return r


def choisir_seuil(scores_val, val, couts):
    """Seuil choisi sur la validation : celui qui coûte le moins si COUTS est rempli, sinon le quantile 99 %
    des scores normaux de validation (provisoire). Pas l'entraînement : les séries de février sont bien plus
    bruitées que celles du 9 mars, le seuil serait trop haut."""
    if not couts:
        normaux = np.concatenate([s[:debut_fin(df)[0]] for s, (_, _, df) in zip(scores_val, val)])
        return float(np.quantile(normaux, 0.99))
    candidats = np.quantile(np.concatenate(scores_val), np.linspace(0, 1, 201))
    totaux = [sum(analyser_serie(s, df, seuil, couts)["coût (€)"] for s, (_, _, df) in zip(scores_val, val))
              for seuil in candidats]
    return float(candidats[int(np.argmin(totaux))])


def sensibilite(scores_val, val):
    """Refait le choix du seuil avec une fausse alerte 5 fois moins chère, puis 5 fois plus chère, pour voir si
    la conclusion (quel détecteur choisir) dépend des valeurs exactes des coûts."""
    lignes = []
    for facteur in (0.2, 1, 5):
        couts = dict(config.COUTS["pompes"], fausse_alerte=config.COUTS["pompes"]["fausse_alerte"] * facteur)
        for m in ("Autoencodeur", "Isolation Forest"):
            seuil = choisir_seuil(scores_val[m], val, couts)
            res = [analyser_serie(s, df, seuil, couts) for s, (_, _, df) in zip(scores_val[m], val)]
            lignes.append({"fausse alerte (€)": couts["fausse_alerte"], "détecteur": m,
                           "épisodes détectés": f"{sum(r['détecté'] for r in res)}/{len(val)}",
                           "fausses alertes": sum(r["fausses alertes"] for r in res),
                           "coût total (€)": round(sum(r["coût (€)"] for r in res))})
    return pd.DataFrame(lignes)


def commande_entrainer():
    skab = tp.charger_skab()
    train, val, _ = ref.decouper(skab)
    blocs = ref.blocs_normaux_train(train, skab["anomaly-free"])
    y_val = np.concatenate([df["anomaly"].values for _, _, df in val])

    lignes, modeles = [], {}
    for nom, v in VARIANTES.items():
        stats = calculer_stats(blocs, v["corrections"])
        blocs_prep = [preparer(b, stats) for b in blocs]
        val_prep = [preparer(df[ref.CAPTEURS].values, stats) for _, _, df in val]
        val_normal = [x[:debut_fin(df)[0]] for x, (_, _, df) in zip(val_prep, val)]
        X_train = fenetres(blocs_prep, v["fenetre"], 2)       # pas de 2 s : deux fenêtres voisines se ressemblent
        X_val = fenetres(val_normal, v["fenetre"], v["fenetre"] // 2)
        for graine in GRAINES:
            modele = entrainer_modele(v, X_train, X_val, graine)
            poids = calculer_poids(modele, blocs_prep, v["fenetre"], v["corrections"])
            s = np.concatenate([score(modele, x, v["fenetre"], poids) for x in val_prep])
            ap = average_precision_score(y_val, s)
            lignes.append({"variante": nom, "graine": graine, "AP val": round(ap, 3)})
            modeles[nom, graine] = (modele, stats, poids)
            print(lignes[-1])

    table = pd.DataFrame(lignes)
    table.to_csv(RESULTATS / "pompes_autoencodeur_variantes_val.csv", index=False)
    moyennes = table.groupby("variante", sort=False)["AP val"].agg(["mean", "std"]).round(3)
    print("\nAP de validation (moyenne et écart-type sur les graines) :\n" + moyennes.to_string())

    # Variante choisie sur la moyenne des graines, puis on garde la graine 0 (pas la meilleure, qui serait un
    # coup de chance sur la validation).
    nom = moyennes["mean"].idxmax()
    modele, stats, poids = modeles[nom, 0]
    torch.save(modele.state_dict(), POIDS)
    REGLAGES.write_text(json.dumps({
        "variante": nom, "moyenne": stats["moyenne"].tolist(), "ecart_type": stats["ecart_type"].tolist(),
        "corrections": stats["corrections"], "poids_capteurs": poids.tolist()}, indent=2))
    print(f"\nRetenu : {nom} (graine 0), sauvegardé dans {POIDS.name}")


def charger():
    r = json.loads(REGLAGES.read_text())
    variante = VARIANTES[r["variante"]]
    modele = creer_modele(variante)
    modele.load_state_dict(torch.load(POIDS))
    stats = {"moyenne": np.array(r["moyenne"]), "ecart_type": np.array(r["ecart_type"]),
             "corrections": r["corrections"]}
    return modele.eval(), variante["fenetre"], stats, np.array(r["poids_capteurs"])


def commande_evaluer(partie, confirmer_test):
    if partie == "test" and not confirmer_test:
        raise SystemExit("Le test ne s'évalue qu'une seule fois, réglages gelés. "
                         "Ajoutez --confirmer-test si c'est bien l'évaluation finale.")
    skab = tp.charger_skab()
    train, val, test = ref.decouper(skab)
    reference = ref.Reference(ref.blocs_normaux_train(train, skab["anomaly-free"]))
    modele, taille, stats, poids = charger()

    def tous_les_scores(ensemble):
        """{détecteur: [score de chaque série]} : l'autoencodeur et les trois détecteurs de la référence."""
        resultat = {"Autoencodeur": []}
        for _, _, df in ensemble:
            x = df[ref.CAPTEURS].values
            resultat["Autoencodeur"].append(score(modele, preparer(x, stats), taille, poids))
            for m, s in reference.scores(x).items():
                resultat.setdefault(m, []).append(s)
        return resultat

    # Seuils choisis sur la validation, puis appliqués tels quels à la partie mesurée.
    scores_val = tous_les_scores(val)
    couts = couts_pompes()
    seuils = {m: choisir_seuil(scores_val[m], val, couts) for m in scores_val}
    ensemble = val if partie == "val" else test
    scores = scores_val if partie == "val" else tous_les_scores(test)

    if not couts:
        print("COUTS['pompes'] n'est pas rempli dans config.py : seuils provisoires.\n")
    lignes, par_serie = [], []
    for m in scores:
        resultats = [analyser_serie(s, df, seuils[m], couts) for s, (_, _, df) in zip(scores[m], ensemble)]
        for r, (_, nom, _) in zip(resultats, ensemble):
            par_serie.append({"détecteur": m, "série": nom, **r})
        y = np.concatenate([df["anomaly"].values for _, _, df in ensemble])
        delais = [r["délai (s)"] for r in resultats if r["détecté"]]
        ligne = {
            "détecteur": m,
            "seuil": round(seuils[m], 4),
            "AP": round(average_precision_score(y, np.concatenate(scores[m])), 3),
            "épisodes détectés": f"{len(delais)}/{len(ensemble)}",
            "délai médian (s)": np.median(delais) if delais else None,
            "séries avec fausse alerte": f"{sum(r['fausses alertes'] > 0 for r in resultats)}/{len(ensemble)}",
        }
        if couts:
            ligne["coût total (€)"] = round(sum(r["coût (€)"] for r in resultats))
        lignes.append(ligne)

    comparaison, par_serie = pd.DataFrame(lignes), pd.DataFrame(par_serie)
    print(comparaison.to_string(index=False))
    print("\nSérie par série :\n" + par_serie.to_string(index=False))
    comparaison.to_csv(RESULTATS / f"pompes_comparaison_{partie}.csv", index=False)
    par_serie.to_csv(RESULTATS / f"pompes_par_serie_{partie}.csv", index=False)
    figure(scores, ensemble, seuils, RESULTATS / f"pompes_scores_{partie}.png")

    if couts and partie == "val":
        table = sensibilite(scores_val, val)
        print("\nSensibilité au coût d'une fausse alerte (validation) :\n" + table.to_string(index=False))
        table.to_csv(RESULTATS / "pompes_sensibilite_couts_val.csv", index=False)


def figure(scores, ensemble, seuils, chemin):
    """Score de l'autoencodeur et de l'Isolation Forest au cours du temps, sur les trois premières séries."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    detecteurs = ["Autoencodeur", "Isolation Forest"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 7))
    for i, (_, nom, df) in enumerate(ensemble[:3]):
        debut, fin = debut_fin(df)
        for j, m in enumerate(detecteurs):
            ax = axes[i, j]
            ax.plot(scores[m][i], lw=0.8)
            ax.axhline(seuils[m], color="red", ls="--", lw=0.8, label="seuil")
            ax.axvspan(debut, fin, color="orange", alpha=0.2, label="anomalie")
            ax.set_title(f"{nom} : {m}", fontsize=9)
            ax.set_xlabel("secondes", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Partie 3, pompes : autoencodeur")
    commandes = parser.add_subparsers(dest="commande", required=True)
    commandes.add_parser("entrainer")
    evaluer = commandes.add_parser("evaluer")
    evaluer.add_argument("--partie", default="val", choices=("val", "test"))
    evaluer.add_argument("--confirmer-test", action="store_true")
    args = parser.parse_args()
    if args.commande == "entrainer":
        commande_entrainer()
    else:
        commande_evaluer(args.partie, args.confirmer_test)


if __name__ == "__main__":
    main()
