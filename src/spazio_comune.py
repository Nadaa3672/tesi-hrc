"""Spazio di incorporazione comune: ogni segnale -> un vettore nello stesso spazio -> valore.

È l'alternativa "appresa dai dati" alla pipeline con le misure leggibili (pipeline.py), sullo
stesso obiettivo (secondi che mancano alla fine della prova), sulle stesse prove e con la
stessa valutazione (addestra su 5 sessioni, prova sulla sesta), così i numeri si confrontano.

Come funziona:

 1. SEQUENZE. Per ogni prova, ogni segnale viene portato a 10 valori al secondo (media degli
    ultimi 100 ms), dall'inizio della prova (+0,5 s, come in pipeline.py) alla fine. Niente
    misure calcolate a mano: posizioni dei punti, valori del viso, volume, orologio.
      corpo       polsi, gomiti e naso rispetto al centro delle spalle (larghezze di spalle)
                  e spostamento del centro delle spalle
      profondita  distanza di busto e testa dalla camera rispetto alla mediana della sessione
      mani        per ogni mano: centro del palmo rispetto alle spalle, apertura, dita
      scatola     mano destra/sinistra sopra la scatola, mano che gioca (da scatola.py)
      testa       yaw, pitch, roll rispetto alla mediana della sessione
      viso        8 valori dei muscoli del viso
      audio       volume sopra il rumore di fondo (medio e massimo)
      polso       rotazione e accelerazione dell'orologio
      battito     battito rispetto alla mediana della sessione
    Il contesto (tempo trascorso, configurazione, sessioni già fatte) entra direttamente nella
    parte finale, come in pipeline.py.
 2. CODIFICATORI. Ogni segnale ha la sua piccola rete convolutiva causale con convoluzioni
    dilatate (come WaveNet, van den Oord et al. 2016): in ogni istante guarda solo il passato
    (circa 6 s) e produce un vettore di DIM numeri.
 3. SPAZIO COMUNE. I vettori di tutti i segnali disponibili in quell'istante vengono mediati:
    un segnale che manca (l'orologio nelle prime 3 sessioni, il viso non trovato) semplicemente
    non entra nella media. Si aggiunge la media dei vettori dall'inizio della prova (memoria
    di quanto si è fatto finora).
 4. STIMA. Una piccola rete (MLP) prende vettore comune, memoria e contesto e dà i secondi che
    mancano. Si addestra minimizzando l'errore assoluto medio, con alcuni segnali spenti a caso
    durante l'addestramento (così il modello non dipende da uno solo).

Valutazione: per ogni sessione, addestramento sulle altre 5 e previsione su questa, negli
stessi istanti delle finestre di pipeline.py (fine di ogni finestra di 2 s, ogni 0,5 s).
La rete parte da numeri casuali: si ripete con --semi semi diversi e si riporta la media.
Iperparametri fissati prima, non scelti guardando le sessioni di prova.

Uso (serve PyTorch: pip install torch):
    python src/spazio_comune.py C:\\datiTesi\\registrazioni
    python src/spazio_comune.py C:\\datiTesi\\registrazioni --ablazioni
Scrive in <cartella>\\pipeline: sequenze_10hz.npz, previsioni_spazio_comune.csv,
risultati_spazio_comune.csv (e ablazioni_spazio_comune.csv).
"""

import argparse
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as pl

HZ = 10
PASSO_S = 1 / HZ
DIM = 16              # dimensione dello spazio comune
CANALI = 16           # canali interni dei codificatori (32 dava 2,20 s con 1 seme ma 3 volte più lento)
GRUPPI = 2            # le prove si dividono in 2 gruppi di lunghezza simile: meno riempimento, stesso risultato
DILATAZIONI = (1, 2, 4, 8, 16)    # con nucleo 3: campo visivo 63 passi = 6,3 s
EPOCHE = 150
LR = 3e-3
SPEGNI_P = 0.15       # probabilità di spegnere un segnale per una prova, in addestramento
MODULI_SEQ = ["corpo", "profondita", "mani", "scatola", "testa", "viso", "audio", "polso", "battito"]


# ----------------------------------------------------------------------------- sequenze

def su_griglia(t, X, griglia):
    """Media dei campioni in (g − 0,1 s, g] per ogni istante g della griglia (NaN se nessuno)."""
    X = np.asarray(X, float).reshape(len(t), -1)
    k = np.searchsorted(griglia, t, side="left")
    ok = (k < len(griglia)) & (t > griglia[np.minimum(k, len(griglia) - 1)] - PASSO_S)
    out = pd.DataFrame(X[ok]).groupby(k[ok]).mean()
    return out.reindex(range(len(griglia))).ffill(limit=5).values      # buchi fino a 0,5 s


def segnali_sessione(base):
    """Tutti i segnali grezzi di una sessione come (tempi, matrice) per modulo."""
    posa = pl.leggi(base, "_pose.csv")
    r = 480 / 640
    info = Path(base + "_info.json")
    if info.exists():
        larghezza, altezza = json.loads(info.read_text(encoding="utf-8"))["risoluzione"]
        r = altezza / larghezza
    spalle = np.hypot(posa.left_shoulder_x - posa.right_shoulder_x,
                      (posa.left_shoulder_y - posa.right_shoulder_y) * r).median()

    def punto(nome):
        p = np.column_stack([posa[f"{nome}_x"], posa[f"{nome}_y"] * r]) / spalle
        p[posa[f"{nome}_vis"].values < pl.SOGLIA_VISIBILITA] = np.nan
        return pl.pulisci(p)

    centro = (punto("left_shoulder") + punto("right_shoulder")) / 2
    corpo = [punto(n) - centro for n in ("right_wrist", "left_wrist", "right_elbow", "left_elbow", "nose")]
    corpo.append(centro - np.nanmedian(centro, axis=0))
    S = {"corpo": (posa.t_s.values, np.hstack(corpo))}

    p3 = pl.leggi(base, "_pose3d_camera.csv")
    if p3 is not None:
        z = np.column_stack([(p3.left_shoulder_z + p3.right_shoulder_z) / 2, p3.nose_z]).astype(float)
        z[(z <= 0.2) | (z > 3.0)] = np.nan
        S["profondita"] = (p3.t_s.values, pl.pulisci(z) - np.nanmedian(z, axis=0))

    mani = pl.leggi(base, "_mani.csv")
    if mani is not None:
        polsi = posa.set_index("frame")[["right_wrist_x", "right_wrist_y", "left_wrist_x", "left_wrist_y"]]
        m = mani.join(polsi, on="frame", how="inner")
        d_dx = np.hypot(m.p0_x - m.right_wrist_x, (m.p0_y - m.right_wrist_y) * r)
        d_sx = np.hypot(m.p0_x - m.left_wrist_x, (m.p0_y - m.left_wrist_y) * r)
        m["lato"] = np.where(d_dx <= d_sx, "dx", "sx")
        c = pd.DataFrame({"frame": posa.frame, "cx": centro[:, 0], "cy": centro[:, 1]}).set_index("frame")
        colonne, tempi = [], posa.t_s.values
        for lato in ("dx", "sx"):
            h = m[m.lato == lato].sort_values("frame").drop_duplicates("frame").join(c, on="frame")
            P = lambda k: np.column_stack([h[f"p{k}_x"], h[f"p{k}_y"] * r])
            misura = np.linalg.norm(P(9) - P(0), axis=1)
            palmo = np.mean([P(k) for k in (0, 5, 9, 13, 17)], 0) / spalle - h[["cx", "cy"]].values
            apertura = np.linalg.norm(P(4) - P(8), axis=1) / misura
            punte = np.stack([(P(k) - P(0)) / misura[:, None] for k in (4, 8, 12, 16, 20)], 1)
            dt = np.maximum(np.diff(h.t_s.values), 1e-3)
            dita = np.r_[np.nan, np.where(np.diff(h.frame.values) <= 2,
                                          np.linalg.norm(np.diff(punte, axis=0), axis=2).mean(1) / dt, np.nan)]
            dita = np.log1p(pd.Series(dita).rolling(5, center=True, min_periods=3).median().values)
            X = pd.DataFrame(np.column_stack([palmo, apertura, dita]), index=h.frame.values)
            colonne.append(X.reindex(posa.frame.values).values)
        S["mani"] = (tempi, np.hstack(colonne))

    sc = pl.leggi(base, "_scatola.csv")
    if sc is not None:
        cols = [c for c in ("sopra_dx", "sopra_sx", "gioco_dx", "gioco_sx") if c in sc]
        S["scatola"] = (sc.t_s.values, sc[cols].values.astype(float))

    viso = pl.leggi(base, "_viso.csv")
    if viso is not None:
        testa = viso[["testa_yaw", "testa_pitch", "testa_roll"]].values
        S["testa"] = (viso.t_s.values, testa - np.nanmedian(testa, axis=0))
        coppia = lambda n: (viso[n + "Left"] + viso[n + "Right"]).values / 2
        S["viso"] = (viso.t_s.values, np.column_stack([
            coppia("eyeBlink"), coppia("eyeLookDown"), coppia("eyeSquint"), coppia("browDown"),
            viso.browInnerUp, viso.jawOpen, coppia("mouthPress"), coppia("mouthSmile")]))

    wav, tempi_audio = Path(base + ".wav"), pl.leggi(base, "_audio_tempi.csv")
    if wav.exists() and tempi_audio is not None:
        with wave.open(str(wav)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        n = int(0.025 * w.getframerate())                              # blocchi di 25 ms
        k = len(x) // n
        db = 20 * np.log10(np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
        db -= np.percentile(db, 20)
        t = np.interp(np.arange(k) * n + n / 2, tempi_audio.campione_iniziale.values, tempi_audio.t_s.values)
        S["audio"] = (t, db)                                           # media e massimo: vedi sotto

    o = pl.leggi(base, "_orologio.csv")
    if o is not None:
        S["polso"] = (o.t_s.values, np.column_stack([
            np.linalg.norm(o[["gyr_x", "gyr_y", "gyr_z"]].values, axis=1),
            np.linalg.norm(o[["lin_x", "lin_y", "lin_z"]].values, axis=1)]))
    b = pl.leggi(base, "_battito.csv")
    if b is not None:
        b = b[b.bpm > 0].dropna(subset=["bpm"])
        S["battito"] = (b.t_s.values, (b.bpm - b.bpm.median()).values)
    return S


def prepara(cartella, file_npz):
    basi = pl.trova_sessioni(cartella)
    prove_tutte, dati = [], {m: [] for m in MODULI_SEQ}
    canali = {}
    for indice, base in enumerate(basi):
        prove = pl.leggi(base, "_prove.csv")
        S = segnali_sessione(base)
        for _, p in prove.iterrows():
            t0 = p.t_inizio + pl.MARGINE_S
            n = int(np.floor((p.t_fine - pl.MARGINE_S - t0) / PASSO_S + 1e-9))
            griglia = t0 + PASSO_S * np.arange(1, n + 1)
            for m in MODULI_SEQ:
                if m not in S:
                    dati[m].append(None)
                    continue
                t, X = S[m]
                if m == "audio":
                    media = su_griglia(t, X, griglia)
                    k = np.searchsorted(griglia, t, side="left")
                    ok = (k < n) & (t > griglia[np.minimum(k, n - 1)] - PASSO_S)
                    massimo = pd.Series(X[ok]).groupby(k[ok]).max().reindex(range(n)).values[:, None]
                    G = np.hstack([media, massimo])
                elif m == "battito":
                    G = np.interp(griglia, t, X)[:, None]
                    vicino = np.abs(t[np.clip(np.searchsorted(t, griglia), 0, len(t) - 1)] - griglia) <= 5
                    G[~vicino] = np.nan
                else:
                    G = su_griglia(t, X, griglia)
                dati[m].append(G.astype(np.float32))
                canali[m] = G.shape[1]
            prove_tutte.append({"sessione": p.sessione, "indice": indice, "prova": p.prova,
                                "configurazione": p.configurazione, "t0": t0, "t_fine": p.t_fine,
                                "passi": n})
        print(f"  {Path(base).name}: {len(prove)} prove")
    meta = pd.DataFrame(prove_tutte)
    salva = {"meta": meta.to_json(), "canali": json.dumps(canali)}
    for m in MODULI_SEQ:
        for i, G in enumerate(dati[m]):
            if G is not None:
                salva[f"{m}_{i}"] = G
    np.savez_compressed(file_npz, **salva)
    return carica(file_npz)


def carica(file_npz):
    z = np.load(file_npz)
    meta = pd.read_json(io.StringIO(str(z["meta"])))
    canali = json.loads(str(z["canali"]))
    dati = {m: [z[f"{m}_{i}"] if f"{m}_{i}" in z else None for i in range(len(meta))] for m in MODULI_SEQ}
    return meta, dati, canali


# ----------------------------------------------------------------------------- modello

def costruisci(canali, moduli, n_contesto):
    import torch
    import torch.nn as nn

    class Blocco(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.d = d
            self.conv = nn.Conv1d(c, c, 3, dilation=d)
            self.uno = nn.Conv1d(c, c, 1)

        def forward(self, x):
            y = nn.functional.pad(x, (2 * self.d, 0))                  # causale: solo il passato
            return x + self.uno(torch.relu(self.conv(y)))

    class Codificatore(nn.Module):
        def __init__(self, c_in):
            super().__init__()
            self.ingresso = nn.Conv1d(c_in, CANALI, 1)
            self.blocchi = nn.Sequential(*[Blocco(CANALI, d) for d in DILATAZIONI])
            self.uscita = nn.Conv1d(CANALI, DIM, 1)

        def forward(self, x):                                          # (B, C, T) -> (B, DIM, T)
            return self.uscita(torch.relu(self.blocchi(self.ingresso(x))))

    class Modello(nn.Module):
        def __init__(self):
            super().__init__()
            self.moduli = list(moduli)
            self.cod = nn.ModuleDict({m: Codificatore(canali[m]) for m in self.moduli})
            self.testa = nn.Sequential(nn.Linear(2 * DIM + n_contesto, 64), nn.ReLU(), nn.Dropout(0.1),
                                       nn.Linear(64, 1))

        def forward(self, X, M, C, spegni=None):
            # X[m]: (B, C_m, T); M[m]: (B, T) 1 se il segnale c'è; C: (B, T, n_contesto)
            somma, conta = 0.0, 0.0
            for m in self.moduli:
                maschera = M[m] if spegni is None else M[m] * spegni[m][:, None]
                e = self.cod[m](X[m]).transpose(1, 2)                   # (B, T, DIM)
                somma = somma + e * maschera[..., None]
                conta = conta + maschera
            if self.moduli:
                comune = somma / conta.clamp(min=1)[..., None]
            else:
                comune = torch.zeros(C.shape[0], C.shape[1], DIM)
            passi = torch.arange(1, C.shape[1] + 1, dtype=torch.float32)[None, :, None]
            memoria = torch.cumsum(comune, 1) / passi                    # media dall'inizio della prova
            return 10 * self.testa(torch.cat([comune, memoria, C], -1)).squeeze(-1)

    return Modello()


def tensori(meta, dati, canali, moduli, indici, stat, con_esperienza):
    """Riempie le prove (lunghezze diverse) fino alla più lunga; normalizza con le statistiche
    dell'addestramento; i valori mancanti diventano 0 e il segnale risulta assente."""
    import torch
    T = int(meta.passi.iloc[indici].max())
    B = len(indici)
    X, M = {}, {}
    for m in moduli:
        x = np.zeros((B, canali[m], T), np.float32)
        mask = np.zeros((B, T), np.float32)
        for b, i in enumerate(indici):
            G = dati[m][i]
            if G is None:
                continue
            g = (G - stat[m][0]) / stat[m][1]
            valido = ~np.isnan(g).all(1)
            x[b, :, :len(g)] = np.nan_to_num(g).T
            mask[b, :len(g)] = valido
        X[m], M[m] = torch.tensor(x), torch.tensor(mask)
    n_ctx = 4 + int(con_esperienza)
    C = np.zeros((B, T, n_ctx), np.float32)
    lunghezza = np.zeros((B, T), np.float32)
    for b, i in enumerate(indici):
        r = meta.iloc[i]
        n = int(r.passi)
        C[b, :n, 0] = (np.arange(1, n + 1) * PASSO_S + pl.MARGINE_S) / 10      # tempo trascorso (decine di s)
        C[b, :n, 1 + ["C1", "C2", "C3"].index(r.configurazione)] = 1
        if con_esperienza:
            C[b, :n, 4] = r.indice / 5
        lunghezza[b, :n] = 1
    return X, M, torch.tensor(C), torch.tensor(lunghezza)


def obiettivo(meta, indici, T):
    import torch
    y = np.zeros((len(indici), T), np.float32)
    peso = np.zeros((len(indici), T), np.float32)
    for b, i in enumerate(indici):
        r = meta.iloc[i]
        n = int(r.passi)
        tempi = r.t0 + PASSO_S * np.arange(1, n + 1)
        y[b, :n] = r.t_fine - tempi
        primo = int(round(pl.FINESTRA / PASSO_S)) - 1                  # come le finestre: dopo 2 s
        peso[b, primo:n] = 1
    return torch.tensor(y), torch.tensor(peso)


def addestra_e_prevedi(meta, dati, canali, moduli, sessione, seme, con_esperienza=True):
    import torch
    torch.manual_seed(seme)
    rng = np.random.default_rng(seme)
    prova = np.flatnonzero(meta.sessione.values == sessione)
    addestra = np.flatnonzero(meta.sessione.values != sessione)
    stat = {}
    for m in moduli:
        pezzi = [dati[m][i] for i in addestra if dati[m][i] is not None]
        tutto = np.concatenate(pezzi) if pezzi else np.zeros((1, canali[m]))
        media, dev = np.nanmean(tutto, 0), np.nanstd(tutto, 0)
        stat[m] = (np.nan_to_num(media), np.where(np.nan_to_num(dev) > 1e-6, np.nan_to_num(dev), 1.0))
    n_ctx = 4 + int(con_esperienza)
    modello = costruisci(canali, moduli, n_ctx)
    ottim = torch.optim.AdamW(modello.parameters(), lr=LR, weight_decay=1e-4)
    # Gruppi di prove di lunghezza simile, ognuno riempito solo fino alla sua prova più lunga.
    # Le reti sono causali e ogni prova è indipendente: sommare i gradienti dei gruppi equivale
    # a un unico passo su tutte le prove insieme, ma con molti meno calcoli sul riempimento.
    ordine = addestra[np.argsort(meta.passi.values[addestra])]
    gruppi = []
    for g in np.array_split(ordine, GRUPPI):
        X, M, C, _ = tensori(meta, dati, canali, moduli, g, stat, con_esperienza)
        y, peso = obiettivo(meta, g, C.shape[1])
        gruppi.append((g, X, M, C, y, peso))
    peso_totale = sum(float(gr[5].sum()) for gr in gruppi)
    for epoca in range(EPOCHE):
        modello.train()
        spento = {m: (rng.random(len(meta)) > SPEGNI_P).astype(np.float32) for m in moduli}
        ottim.zero_grad()
        for g, X, M, C, y, peso in gruppi:
            spegni = {m: torch.tensor(spento[m][g]) for m in moduli}
            stima = modello(X, M, C, spegni)
            perdita = (torch.abs(stima - y) * peso).sum() / peso_totale
            perdita.backward()
        ottim.step()
    modello.eval()
    Xp, Mp, Cp, _ = tensori(meta, dati, canali, moduli, prova, stat, con_esperienza)
    with torch.no_grad():
        stima = torch.clamp(modello(Xp, Mp, Cp), min=0).numpy()
    return prova, stima


def valuta(meta, dati, canali, finestre, moduli, semi, con_esperienza=True):
    """Previsioni nelle stesse finestre di pipeline.py, media sui semi."""
    previsto = np.zeros((len(semi), len(finestre)))
    chiave = {(r.sessione, r.prova): i for i, r in meta.iterrows()}
    for s_i, seme in enumerate(semi):
        for sessione in meta.sessione.unique():
            prova, stima = addestra_e_prevedi(meta, dati, canali, moduli, sessione, seme, con_esperienza)
            riga = {i: b for b, i in enumerate(prova)}
            for j in np.flatnonzero(finestre.sessione.values == sessione):
                f = finestre.iloc[j]
                i = chiave[(f.sessione, f.prova)]
                k = int(round((f.b - meta.t0[i]) / PASSO_S)) - 1
                previsto[s_i, j] = stima[riga[i], min(k, int(meta.passi[i]) - 1)]
    return previsto


def riassunto(finestre, previsto):
    """Media e intervallo (min–max) dell'errore tra i semi."""
    per_seme = [pl.riassunto(finestre, p) for p in previsto]
    out = {k: float(np.mean([r[k] for r in per_seme])) for k in per_seme[0]}
    out["MAE_min_semi"] = float(min(r["MAE"] for r in per_seme))
    out["MAE_max_semi"] = float(max(r["MAE"] for r in per_seme))
    return out


def main():
    parser = argparse.ArgumentParser(description="Spazio di incorporazione comune (reti causali per segnale).")
    parser.add_argument("cartella")
    parser.add_argument("--semi", type=int, default=3)
    parser.add_argument("--senza", nargs="*", default=[], choices=MODULI_SEQ)
    parser.add_argument("--ablazioni", action="store_true")
    parser.add_argument("--ricalcola", action="store_true", help="Ricostruisce le sequenze")
    parser.add_argument("--solo-sequenze", action="store_true", help="Prepara le sequenze e si ferma")
    args = parser.parse_args()

    uscita = Path(args.cartella) / "pipeline"
    uscita.mkdir(exist_ok=True)
    file_npz = uscita / "sequenze_10hz.npz"
    inizio = time.time()
    if file_npz.exists() and not args.ricalcola:
        meta, dati, canali = carica(file_npz)
        print(f"Sequenze lette da {file_npz.name}")
    else:
        meta, dati, canali = prepara(args.cartella, file_npz)
    if args.solo_sequenze:
        print(f"Sequenze in {file_npz}; canali: {canali}")
        return
    file_finestre = uscita / f"finestre_{pl.FINESTRA:g}s_{pl.PASSO:g}s.csv"
    if not file_finestre.exists():
        raise SystemExit("Esegui prima pipeline.py: servono le stesse finestre per confrontare.")
    finestre = pd.read_csv(file_finestre, usecols=["sessione", "prova", "configurazione", "durata_s",
                                                   "t_inizio", "b", "manca_s"])
    semi = list(range(args.semi))
    moduli = [m for m in MODULI_SEQ if m not in args.senza and m in canali]
    print(f"{meta.sessione.nunique()} sessioni, {len(meta)} prove, {len(finestre)} istanti di valutazione; "
          f"moduli: {', '.join(moduli)}; {len(semi)} semi")

    file_ris = uscita / "risultati_spazio_comune.csv"
    if args.ablazioni and file_ris.exists() and not args.ricalcola and not args.senza:
        ris = pd.read_csv(file_ris).iloc[0].drop("modello").astype(float).to_dict()
        print("Risultato con tutti i moduli letto da", file_ris.name)
    else:
        previsto = valuta(meta, dati, canali, finestre, moduli, semi)
        ris = riassunto(finestre, previsto)
        P = finestre[["sessione", "prova", "b", "manca_s"]].copy()
        P["previsto_spazio_comune"] = np.round(previsto.mean(0), 3)
        for k, p in enumerate(previsto):
            P[f"previsto_seme{k}"] = np.round(p, 3)
        P.to_csv(uscita / "previsioni_spazio_comune.csv", index=False)
        ris["MAE_media_dei_semi"] = float(np.abs(previsto.mean(0) - finestre.manca_s.values).mean())
        pd.DataFrame([{"modello": "spazio comune", **ris}]).to_csv(file_ris, index=False, float_format="%.3f")
    print(f"\nSpazio comune: MAE {ris['MAE']:.2f} s (semi: {ris['MAE_min_semi']:.2f}–{ris['MAE_max_semi']:.2f}; "
          f"media delle previsioni dei semi {ris.get('MAE_media_dei_semi', float('nan')):.2f}), "
          f"prima metà {ris['MAE_prima_meta']:.2f}")
    print("Per sessione:", ", ".join(f"{k[4:]} {v:.2f}" for k, v in ris.items()
                                     if k.startswith("MAE_") and k not in ("MAE_prima_meta", "MAE_min_semi",
                                                                           "MAE_max_semi", "MAE_media_dei_semi")))
    print(f"({time.time() - inizio:.0f} s)")

    if args.ablazioni:
        # ogni prova si salva appena finita: se il comando si interrompe, rilanciandolo riparte
        # da dove era arrivato (con gli stessi moduli e semi)
        parziale = uscita / "ablazioni_spazio_comune_parziale.csv"
        fatte = pd.read_csv(parziale) if parziale.exists() else pd.DataFrame(columns=["prova"])
        prove_abl = [(f"senza {m}", [x for x in moduli if x != m]) for m in moduli] + [("solo contesto", [])]
        for nome, mod in prove_abl:
            if nome in set(fatte.prova):
                continue
            r = riassunto(finestre, valuta(meta, dati, canali, finestre, mod, semi))
            fatte = pd.concat([fatte, pd.DataFrame([{"prova": nome, **r}])], ignore_index=True)
            fatte.to_csv(parziale, index=False)
            print(f"  {nome}: {r['MAE']:.2f}  ({time.time() - inizio:.0f} s)")
        A = pd.concat([pd.DataFrame([{"prova": "tutti", **ris}]), fatte], ignore_index=True)
        A["delta_MAE"] = A.MAE - ris["MAE"]
        A.to_csv(uscita / "ablazioni_spazio_comune.csv", index=False, float_format="%.3f")
        print(A[["prova", "MAE", "MAE_min_semi", "MAE_max_semi", "MAE_prima_meta", "delta_MAE"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
