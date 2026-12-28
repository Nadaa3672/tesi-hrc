"""Misure per ogni prova del task con i blocchetti.

Per ogni sessione serve *_prove.csv (da dividi_prove.py). Per ogni prova si
calcolano, tra il battito di inizio e quello di fine (tolti 0,5 s a ciascun capo,
per non contare il battito stesso):

  Polso destro (nell'immagine, *_pose.csv, in "unità spalle" = larghezza delle spalle):
    velocita_media      velocità media del polso (spalle/s)
    velocita_p90        velocità "alta" tipica: 90° percentile (spalle/s)
    percorso            strada percorsa dal polso (spalle)
    quota_ferma         frazione del tempo con il polso fermo (sotto SOGLIA_FERMO)
    pause               numero di pause: polso fermo per almeno PAUSA_MIN secondi
    sottomovimenti_per_blocco  picchi di velocità per blocchetto: più sono, meno il
                        movimento è fluido (ogni esitazione o correzione ne aggiunge)
  Testa (da *_viso.csv):
    sguardi_sinistra    quante volte la testa gira verso il lato dei post-it e della
                        torre (sinistra dell'immagine) di almeno SOGLIA_SGUARDO gradi
                        rispetto alla posizione tipica delle C1 della stessa sessione
                        (nelle C1 non serve guardare da quella parte). Nelle C2 conta
                        quindi soprattutto gli sguardi ai post-it; nelle C3 la torre.
  Scatola (solo se c'è *_scatola.csv, da scatola.py):
    episodi_scatola     quante volte una mano va sopra la scatola (circa uno per blocchetto)
    tempo_scatola       secondi con una mano sopra la scatola
    episodio_piu_lungo  il più lungo (s): esitazioni e correzioni lo allungano
    gioco_s             secondi di "mano che gioca": sopra la scatola, dita in movimento con il
                        palmo quasi fermo (per far entrare o sistemare il blocchetto)
    dita_sopra          movimento tipico delle dita sopra la scatola (mediana, misure di mano/s)
  Orologio (solo se importato, *_orologio.csv e *_battito.csv):
    battito_medio       bpm medio
    rotazione_polso     velocità di rotazione media del polso (rad/s, giroscopio)

Perché il polso nell'immagine e non in metri dalla profondità: verificato il 16/12 sulle
prove C1 (stesso compito in ogni sessione) che il percorso in metri cambia da 3,0 a 5,8 m
tra le sessioni quasi solo per la componente di profondità (z: da 1,1 a 4,4 m), mentre
quella laterale resta tra 2,5 e 3,0 m e il percorso nell'immagine tra 15 e 18 spalle.
La profondità nel punto del polso legge spesso l'oggetto davanti (blocchetto, scatola,
tavolo) quando la mano ci passa sopra: per le velocità non è affidabile.

Scrive *_misure_prove.csv accanto a ogni sessione e, con --tutte, un unico file
misure_prove_tutte.csv nella cartella delle registrazioni.

Uso:
    python src/misure_prove.py C:\\datiTesi\\registrazioni\\20261212_165706_normale1 ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MARGINE_S = 0.5          # secondi tolti all'inizio e alla fine (battiti)
SOGLIA_VISIBILITA = 0.5
SOGLIA_FERMO = 0.15      # spalle/s: sotto, il polso è fermo (come in misure.py)
PAUSA_MIN = 0.5          # s
SOGLIA_PICCO = 0.5       # spalle/s (≈0,15 m/s): un picco conta come sotto-movimento se supera questa
DISTANZA_PICCHI = 0.25   # s minimi tra due picchi
SOGLIA_SGUARDO = 12.0    # gradi rispetto alla mediana delle C1 della sessione
BLOCCHI = {"C1": 6, "C2": 6, "C3": 3}


def media_mobile(x, n):
    return pd.Series(x).rolling(n, center=True, min_periods=1).mean().values


def traiettoria_polso(posa, rapporto):
    """Polso destro nell'immagine, in unità spalle, un po' smussato (mediana poi media su 5)."""
    t = posa["t_s"].values
    spalle = np.hypot(posa.left_shoulder_x - posa.right_shoulder_x,
                      (posa.left_shoulder_y - posa.right_shoulder_y) * rapporto).median()
    p = np.column_stack([posa.right_wrist_x.values, posa.right_wrist_y.values * rapporto]) / spalle
    p[posa.right_wrist_vis.values < SOGLIA_VISIBILITA] = np.nan
    p = pd.DataFrame(p).rolling(5, center=True, min_periods=3).median().values
    p = pd.DataFrame(p).interpolate(limit=15, limit_area="inside").values
    p = np.column_stack([media_mobile(p[:, k], 5) for k in range(2)])
    return t, p


def picchi(v, t):
    """Indici dei massimi locali di velocità sopra SOGLIA_PICCO, distanti almeno DISTANZA_PICCHI."""
    candidati = np.where((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]) & (v[1:-1] > SOGLIA_PICCO))[0] + 1
    scelti = []
    for i in candidati[np.argsort(-v[candidati])]:
        if all(abs(t[i] - t[j]) >= DISTANZA_PICCHI for j in scelti):
            scelti.append(i)
    return sorted(scelti)


def episodi(maschera, t, durata_min=0.0):
    """Numero di tratti consecutivi in cui la maschera è vera, lunghi almeno durata_min secondi."""
    n, inizio = 0, None
    for i, m in enumerate(np.r_[maschera, False]):
        if m and inizio is None:
            inizio = i
        elif not m and inizio is not None:
            if t[min(i, len(t) - 1)] - t[inizio] >= durata_min:
                n += 1
            inizio = None
    return n


def misure_polso(t, p, a, b, configurazione):
    m = (t >= a) & (t <= b)
    tt, pp = t[m], p[m]
    ok = ~np.isnan(pp).any(axis=1)
    if ok.sum() < 10:
        return {}
    tt, pp = tt[ok], pp[ok]
    dt = np.diff(tt)
    passo = np.linalg.norm(np.diff(pp, axis=0), axis=1)
    v = np.r_[0, passo / np.maximum(dt, 1e-3)]
    v = media_mobile(v, 3)
    ferma = v < SOGLIA_FERMO
    return {
        "copertura_polso": round(ok.mean() if len(ok) else 0, 3),
        "velocita_media": round(float(np.mean(v)), 3),
        "velocita_p90": round(float(np.percentile(v, 90)), 3),
        "percorso": round(float(passo.sum()), 2),
        "quota_ferma": round(float(ferma.mean()), 3),
        "pause": episodi(ferma, tt, PAUSA_MIN),
        "sottomovimenti_per_blocco": round(len(picchi(v, tt)) / BLOCCHI[configurazione], 2),
    }


def misure_testa(viso, a, b, centro, segno):
    if viso is None:
        return {}
    m = (viso["t_s"] >= a) & (viso["t_s"] <= b)
    yaw = viso.loc[m, "testa_yaw"].values
    if len(yaw) < 10:
        return {}
    verso_sinistra = segno * (yaw - centro) > SOGLIA_SGUARDO
    return {"sguardi_sinistra": episodi(verso_sinistra, viso.loc[m, "t_s"].values, 0.2),
            "quota_sguardo_sinistra": round(float(verso_sinistra.mean()), 3)}


def misure_scatola(scatola, a, b):
    if scatola is None:
        return {}
    m = ((scatola["t_s"] >= a) & (scatola["t_s"] <= b)).values
    x, t = scatola.sopra.values[m].astype(int), scatola.t_s.values[m]
    if len(x) < 10:
        return {}
    passo = np.median(np.diff(t))
    salti = np.diff(np.r_[0, x, 0])
    durate = (np.flatnonzero(salti == -1) - np.flatnonzero(salti == 1)) * passo
    out = {"episodi_scatola": len(durate), "tempo_scatola": round(float(x.sum() * passo), 2),
           "episodio_piu_lungo": round(float(durate.max()), 2) if len(durate) else 0.0}
    if "gioco" in scatola:
        out["gioco_s"] = round(float(scatola.gioco.values[m].sum() * passo), 2)
        dita = np.concatenate([scatola[f"dita_{l}"].values[m][scatola[f"sopra_{l}"].values[m] == 1]
                               for l in ("dx", "sx")])
        dita = dita[~np.isnan(dita)]
        out["dita_sopra"] = round(float(np.median(dita)), 3) if len(dita) >= 10 else np.nan
    return out


def misure_orologio(orologio, battito, a, b):
    out = {}
    if orologio is not None:
        m = (orologio["t_s"] >= a) & (orologio["t_s"] <= b)
        g = orologio.loc[m, ["gyr_x", "gyr_y", "gyr_z"]].dropna()
        if len(g) > 25:
            out["rotazione_polso"] = round(float(np.linalg.norm(g.values, axis=1).mean()), 3)
    if battito is not None:
        m = (battito["t_s"] >= a) & (battito["t_s"] <= b)
        bpm = battito.loc[m, "bpm"].dropna()
        bpm = bpm[bpm > 0]
        if len(bpm) >= 3:
            out["battito_medio"] = round(float(bpm.mean()), 1)
    return out


def leggi(base, suffisso):
    percorso = Path(base + suffisso)
    return pd.read_csv(percorso) if percorso.exists() else None


def elabora(base):
    base = str(Path(base)).removesuffix(".mp4")
    prove = leggi(base, "_prove.csv")
    posa = leggi(base, "_pose.csv")
    if prove is None or posa is None:
        print(f"{Path(base).name}: mancano _prove.csv o _pose.csv, salto.")
        return None
    rapporto = 480 / 640
    info = Path(base + "_info.json")
    if info.exists():
        larghezza, altezza = json.loads(info.read_text(encoding="utf-8"))["risoluzione"]
        rapporto = altezza / larghezza
    t, p = traiettoria_polso(posa, rapporto)
    viso = leggi(base, "_viso.csv")
    centro, segno = 0.0, 1.0
    if viso is not None:
        def dentro(configurazione):
            m = np.zeros(len(viso), bool)
            for _, r in prove[prove.configurazione == configurazione].iterrows():
                m |= ((viso["t_s"] >= r.t_inizio) & (viso["t_s"] <= r.t_fine)).values
            return m
        centro = float(viso.loc[dentro("C1"), "testa_yaw"].median())
        # da che parte è la "sinistra dell'immagine" per testa_yaw: nelle C3 la torre si
        # costruisce a sinistra, quindi la mediana delle C3 si sposta da quella parte
        # (verificato il 16/12: in tutte le sessioni testa_yaw diminuisce, cioè segno -1)
        segno = 1.0 if viso.loc[dentro("C3"), "testa_yaw"].median() > centro else -1.0
    orologio = leggi(base, "_orologio.csv")
    battito = leggi(base, "_battito.csv")
    scatola = leggi(base, "_scatola.csv")

    righe = []
    for _, r in prove.iterrows():
        a, b = r.t_inizio + MARGINE_S, r.t_fine - MARGINE_S
        riga = {k: r[k] for k in ("sessione", "condizione", "prova", "configurazione", "ordine",
                                  "errore_voluto", "durata_s")}
        riga.update(misure_polso(t, p, a, b, r.configurazione))
        riga.update(misure_testa(viso, a, b, centro, segno))
        riga.update(misure_scatola(scatola, a, b))
        riga.update(misure_orologio(orologio, battito, a, b))
        righe.append(riga)
    tabella = pd.DataFrame(righe)
    tabella.to_csv(base + "_misure_prove.csv", index=False)
    print(f"{Path(base).name}: {len(tabella)} prove misurate.")
    return tabella


def main():
    parser = argparse.ArgumentParser(description="Misure per ogni prova del task con i blocchetti.")
    parser.add_argument("sessioni", nargs="+")
    parser.add_argument("--tutte", help="File in cui unire le misure di tutte le sessioni")
    args = parser.parse_args()
    tabelle = [x for x in (elabora(s) for s in args.sessioni) if x is not None]
    if args.tutte and tabelle:
        pd.concat(tabelle).to_csv(args.tutte, index=False)
        print(f"Tutte le misure in {args.tutte}")


if __name__ == "__main__":
    main()
