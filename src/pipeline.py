"""Pipeline 1.0: da tutti i segnali di una sessione a un valore finale.

Il valore finale è una stima (regressione), non una classificazione: per ogni istante
di una prova, QUANTI SECONDI MANCANO ALLA FINE DELLA PROVA. È legato a come la
condizione della persona (distrazione, errori, allenamento) influenza il compito, che è
quello che interessa al robot: se la persona va più piano del solito, il robot lo vede
prima che la prova finisca.

Come funziona, in quattro passi:

 1. FINESTRE. Ogni prova (tra il battito di inizio e quello di fine, da *_prove.csv) viene
    tagliata in finestre di FINESTRA secondi che avanzano di PASSO secondi. Si tolgono
    0,5 s a ciascun capo per non contare i battiti di mani.
 2. MODULI. Ogni modulo legge un tipo di segnale e calcola le sue misure per ogni
    finestra. I moduli sono indipendenti e si possono spegnere (--senza), per gli studi
    ablativi:
      contesto    tempo trascorso dall'inizio della prova e configurazione (C1/C2/C3):
                  è quello che il robot sa comunque, senza sensori
      esperienza  quante sessioni la persona ha già fatto (0 = la prima)
      corpo       polsi, spalle e testa nell'immagine (*_pose.csv), in larghezze di spalle
      profondita  distanza del busto e della testa dalla camera (*_pose3d_camera.csv)
      mani        apertura della mano e movimento delle dita (*_mani.csv)
      scatola     mano sopra la scatola (*_scatola.csv, da scatola.py): quanto tempo, quanti
                  episodi dall'inizio della prova, da quanto dura quello in corso
      testa       orientamento della testa (*_viso.csv)
      viso        alcuni valori dei muscoli del viso (*_viso.csv)
      audio       volume e quota di suono (*.wav)
      polso       rotazione e accelerazione dell'orologio (*_orologio.csv)
      battito     battito cardiaco dell'orologio (*_battito.csv)
 3. MODELLI. Tre modi di stimare il tempo che manca, dal più semplice:
      mediana     nessun sensore: durata tipica della configurazione (dalle sessioni di
                  addestramento) meno il tempo già trascorso. È la base da battere.
      ridge       regressione lineare regolarizzata su tutte le misure
      boosting    alberi di decisione in sequenza (gradient boosting), che colgono anche
                  relazioni non lineari e accettano i valori mancanti (l'orologio c'è
                  solo nelle ultime 3 sessioni)
 4. VALUTAZIONE su una sessione mai vista: si addestra su 5 sessioni e si prova sulla
    sesta, a turno per tutte (leave-one-session-out). Misura principale: errore medio
    assoluto in secondi (MAE). Con --ablazioni si ripete togliendo un modulo alla volta
    e usando un modulo alla volta insieme al contesto.

Alcune misure si riferiscono alla mediana della sessione (per esempio la posizione del
busto o il volume di fondo): corrisponde a una breve calibrazione iniziale, e non usa
mai il tempo che manca né la condizione della sessione.

Uso (dalla cartella del progetto):
    python src/pipeline.py C:\\datiTesi\\registrazioni
    python src/pipeline.py C:\\datiTesi\\registrazioni --ablazioni
    python src/pipeline.py C:\\datiTesi\\registrazioni --senza audio viso
Scrive tutto in <cartella>\\pipeline (finestre, previsioni, risultati, grafici).
"""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd

FINESTRA = 2.0           # s
PASSO = 0.5              # s
MARGINE_S = 0.5          # s tolti all'inizio e alla fine della prova (battiti di mani)
SOGLIA_VISIBILITA = 0.5
SOGLIA_FERMO = 0.15      # spalle/s, come in misure_prove.py
SOGLIA_PICCO = 0.5       # spalle/s, come in misure_prove.py
SOGLIA_TESTA = 12.0      # gradi dalla mediana della sessione
POLSO_FERMO_MANI = 0.3   # spalle/s: sotto, il polso è quasi fermo e si guardano le dita
BLOCCHI = {"C1": 6, "C2": 6, "C3": 3}
MODULI = ["contesto", "esperienza", "corpo", "profondita", "mani", "scatola", "testa", "viso",
          "audio", "polso", "battito"]


# ----------------------------------------------------------------------------- utilità

def leggi(base, suffisso):
    p = Path(str(base) + suffisso)
    return pd.read_csv(p) if p.exists() else None


def media_mobile(x, n):
    return pd.Series(x).rolling(n, center=True, min_periods=1).mean().values


def pulisci(xy, n_mediana=5, buco_max=15):
    """Mediana mobile (toglie gli scatti isolati) e riempie i buchi brevi."""
    xy = pd.DataFrame(xy).rolling(n_mediana, center=True, min_periods=3).median()
    return xy.interpolate(limit=buco_max, limit_area="inside").values


def velocita(t, xy):
    """Velocità (unità al secondo) di una traiettoria 2D o 3D, un po' smussata."""
    passo = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    v = np.r_[np.nan, passo / np.maximum(np.diff(t), 1e-3)]
    return media_mobile(v, 3), np.r_[0.0, np.nan_to_num(passo)]


class Finestre:
    """Indici dei campioni di una serie temporale che cadono in ogni finestra [a, b)."""

    def __init__(self, t, a, b):
        self.i = np.searchsorted(t, a)
        self.j = np.searchsorted(t, b)

    def applica(self, x, funzione, minimo=3):
        out = np.full(len(self.i), np.nan)
        for k, (i, j) in enumerate(zip(self.i, self.j)):
            pezzo = x[i:j]
            pezzo = pezzo[~np.isnan(pezzo)]
            if len(pezzo) >= minimo:
                out[k] = funzione(pezzo)
        return out


def quota_sopra(soglia):
    return lambda x: float(np.mean(x > soglia))


# ----------------------------------------------------------------------------- finestre

def crea_finestre(prove, finestra, passo):
    righe = []
    for _, r in prove.iterrows():
        inizio, fine = r.t_inizio + MARGINE_S, r.t_fine - MARGINE_S
        for b in np.arange(inizio + finestra, fine + 1e-9, passo):
            righe.append({"sessione": r.sessione, "condizione": r.condizione, "prova": r.prova,
                          "configurazione": r.configurazione, "errore_voluto": bool(r.errore_voluto),
                          "durata_s": r.durata_s, "t_inizio": r.t_inizio, "t_fine": r.t_fine,
                          "a": b - finestra, "b": b, "manca_s": r.t_fine - b})
    return pd.DataFrame(righe)


# ----------------------------------------------------------------------------- moduli

def modulo_contesto(S, F):
    out = pd.DataFrame({"ctx_trascorso_s": F.b - F.t_inizio})
    for c in ("C1", "C2", "C3"):
        out[f"ctx_{c}"] = (F.configurazione == c).astype(float)
    out["ctx_blocchi"] = F.configurazione.map(BLOCCHI).astype(float)
    return out


def modulo_esperienza(S, F):
    return pd.DataFrame({"esp_sessioni_prima": np.full(len(F), float(S["indice"]))})


def modulo_corpo(S, F):
    posa = S["posa"]
    t = posa.t_s.values
    r = S["rapporto"]
    spalle = np.hypot(posa.left_shoulder_x - posa.right_shoulder_x,
                      (posa.left_shoulder_y - posa.right_shoulder_y) * r).median()

    def punto(nome):
        p = np.column_stack([posa[f"{nome}_x"], posa[f"{nome}_y"] * r]) / spalle
        p[posa[f"{nome}_vis"].values < SOGLIA_VISIBILITA] = np.nan
        return pulisci(p)

    dx, sx = punto("right_wrist"), punto("left_wrist")
    busto = (punto("left_shoulder") + punto("right_shoulder")) / 2
    naso = punto("nose")
    v_dx, passo_dx = velocita(t, dx)
    v_sx, _ = velocita(t, sx)
    v_busto, _ = velocita(t, busto)

    # Sotto-movimenti: picchi di velocità del polso destro (come misure_prove.py), contati
    # dall'inizio della prova fino alla fine della finestra; idem per la strada percorsa.
    from scipy.signal import find_peaks
    fps = 1 / np.median(np.diff(t))
    picchi, _ = find_peaks(np.nan_to_num(v_dx), height=SOGLIA_PICCO,
                           distance=max(1, int(round(0.25 * fps))))
    t_picchi = t[picchi]
    strada = np.cumsum(passo_dx)

    W = Finestre(t, F.a.values, F.b.values)
    i0 = np.searchsorted(t, F.t_inizio.values + MARGINE_S)
    ib = np.clip(np.searchsorted(t, F.b.values) - 1, 0, len(t) - 1)
    altezza_busto = busto[:, 1] - np.nanmedian(busto[:, 1])
    collo = (busto[:, 1] - naso[:, 1]) - np.nanmedian(busto[:, 1] - naso[:, 1])
    return pd.DataFrame({
        "corpo_v_dx_media": W.applica(v_dx, np.mean),
        "corpo_v_dx_p90": W.applica(v_dx, lambda x: np.percentile(x, 90)),
        "corpo_v_dx_std": W.applica(v_dx, np.std),
        "corpo_quota_ferma": W.applica(v_dx, lambda x: float(np.mean(x < SOGLIA_FERMO))),
        "corpo_v_sx_media": W.applica(v_sx, np.mean),
        "corpo_distanza_polsi": W.applica(np.linalg.norm(dx - sx, axis=1), np.mean),
        "corpo_v_busto": W.applica(v_busto, np.mean),
        "corpo_altezza_busto": W.applica(altezza_busto, np.mean),
        "corpo_collo": W.applica(collo, np.mean),
        "corpo_strada_finora": strada[ib] - strada[np.minimum(i0, ib)],
        "corpo_picchi_finora": (np.searchsorted(t_picchi, F.b.values)
                                - np.searchsorted(t_picchi, F.t_inizio.values + MARGINE_S)).astype(float),
    })


def modulo_profondita(S, F):
    """Solo busto e testa: sono quasi sempre visibili. Il polso no (vedi misure_prove.py:
    quando la mano passa sopra un oggetto la profondità legge l'oggetto)."""
    p3 = S["posa3d"]
    if p3 is None:
        return pd.DataFrame(index=F.index)
    t = p3.t_s.values
    z_busto = ((p3.left_shoulder_z + p3.right_shoulder_z) / 2).values.astype(float)
    z_naso = p3.nose_z.values.astype(float)
    for z in (z_busto, z_naso):
        z[(z <= 0.2) | (z > 3.0)] = np.nan        # fuori dal campo della camera: non valido
    z_busto = pulisci(z_busto[:, None])[:, 0] - np.nanmedian(z_busto)
    z_naso = pulisci(z_naso[:, None])[:, 0] - np.nanmedian(z_naso)
    W = Finestre(t, F.a.values, F.b.values)
    return pd.DataFrame({
        "prof_busto_m": W.applica(z_busto, np.mean),
        "prof_busto_std": W.applica(z_busto, np.std),
        "prof_testa_m": W.applica(z_naso, np.mean),
    })


def modulo_mani(S, F):
    """Ogni mano trovata viene assegnata al polso del corpo più vicino (destro o sinistro),
    così non dipende dall'etichetta Left/Right del modello delle mani."""
    mani, posa, r = S["mani"], S["posa"], S["rapporto"]
    if mani is None:
        return pd.DataFrame(index=F.index)
    spalle = np.hypot(posa.left_shoulder_x - posa.right_shoulder_x,
                      (posa.left_shoulder_y - posa.right_shoulder_y) * r).median()
    polsi = posa.set_index("frame")[["right_wrist_x", "right_wrist_y", "left_wrist_x", "left_wrist_y"]]
    m = mani.join(polsi, on="frame", how="inner")
    p = {k: np.column_stack([m[f"p{k}_x"], m[f"p{k}_y"] * r]) for k in (0, 4, 8, 9, 12, 16, 20)}
    d_dx = np.hypot(m.p0_x - m.right_wrist_x, (m.p0_y - m.right_wrist_y) * r)
    d_sx = np.hypot(m.p0_x - m.left_wrist_x, (m.p0_y - m.left_wrist_y) * r)
    m["lato"] = np.where(d_dx <= d_sx, "dx", "sx")
    misura = np.linalg.norm(p[9] - p[0], axis=1)                      # polso → base del medio
    m["apertura"] = np.linalg.norm(p[4] - p[8], axis=1) / misura      # pollice ↔ indice
    m["punte"] = list(np.stack([(p[k] - p[0]) / misura[:, None] for k in (4, 8, 12, 16, 20)], 1))
    m["polso_xy"] = list(p[0] / spalle)

    t_fot = posa.t_s.values
    W_fot = Finestre(t_fot, F.a.values, F.b.values)
    out = {}
    presenti = {}
    for lato in ("dx", "sx"):
        h = m[m.lato == lato].sort_values("frame").drop_duplicates("frame")
        t = h.t_s.values
        if len(h) < 10:
            continue
        punte = np.stack(h.punte.values)                               # (n, 5, 2)
        dt = np.maximum(np.diff(t), 1e-3)
        dita = np.r_[np.nan, np.linalg.norm(np.diff(punte, axis=0), axis=2).mean(1) / dt]
        polso = np.stack(h.polso_xy.values)
        v_polso = np.r_[np.nan, np.linalg.norm(np.diff(polso, axis=0), axis=1) / dt]
        dita[np.r_[False, np.diff(h.frame.values) > 2]] = np.nan      # niente salti tra buchi
        v_polso[np.isnan(dita)] = np.nan
        dita_fermo = np.where(v_polso < POLSO_FERMO_MANI, dita, np.nan)
        W = Finestre(t, F.a.values, F.b.values)
        out[f"mani_apertura_{lato}"] = W.applica(h.apertura.values, np.median)
        # mediana e non media: quando la mano è vista di taglio la sua misura è piccola e il
        # movimento delle dita, diviso per la misura, ha valori isolati molto alti
        out[f"mani_dita_{lato}"] = W.applica(dita, np.median)
        out[f"mani_dita_polso_fermo_{lato}"] = W.applica(dita_fermo, np.median, minimo=2)
        presenti[lato] = np.isin(posa.frame.values, h.frame.values).astype(float)
    if "dx" in presenti and "sx" in presenti:
        out["mani_quota_due"] = W_fot.applica(presenti["dx"] * presenti["sx"], np.mean)
    return pd.DataFrame(out)


def modulo_scatola(S, F):
    """Episodi con una mano sopra la scatola (scatola.py usa la profondità per distinguere la
    mano sopra la scatola da quella appoggiata al tavolo dietro). Verificato il 28/12: nelle C2
    gli episodi per prova sono 6 (mediana), uno per blocchetto, e il tempo sopra la scatola
    spiega quasi tutto il rallentamento con la distrazione."""
    sc = S["scatola"]
    nomi = ("scatola_quota_sopra", "scatola_quota_sopra_dx", "scatola_episodi_finora",
            "scatola_tempo_finora", "scatola_episodio_in_corso", "scatola_quota_gioco",
            "scatola_gioco_finora", "scatola_dita_sopra")
    if sc is None:
        return pd.DataFrame({c: np.full(len(F), np.nan) for c in nomi})
    t, x = sc.t_s.values, sc.sopra.values.astype(bool)
    dt = np.r_[np.diff(t), 0]
    inizi = t[np.flatnonzero(np.diff(np.r_[0, x.astype(int)]) == 1)]
    tempo_cumulato = np.cumsum(np.where(x, dt, 0))
    # da quanto tempo la mano è sopra la scatola senza interruzioni (0 se non c'è)
    in_corso = np.zeros(len(x))
    for i in range(1, len(x)):
        in_corso[i] = in_corso[i - 1] + dt[i - 1] if x[i] and x[i - 1] else 0.0
    W = Finestre(t, F.a.values, F.b.values)
    da = F.t_inizio.values + MARGINE_S
    i0 = np.searchsorted(t, da)
    ib = np.clip(np.searchsorted(t, F.b.values) - 1, 0, len(t) - 1)
    return pd.DataFrame({
        "scatola_quota_sopra": W.applica(x.astype(float), np.mean),
        "scatola_quota_sopra_dx": W.applica(sc.sopra_dx.values.astype(float), np.mean),
        "scatola_episodi_finora": (np.searchsorted(inizi, F.b.values) - np.searchsorted(inizi, da)).astype(float),
        "scatola_tempo_finora": tempo_cumulato[ib] - tempo_cumulato[np.minimum(i0, ib)],
        "scatola_episodio_in_corso": np.minimum(in_corso[ib], F.b.values - da),
        **misure_gioco(sc, t, dt, W, i0, ib),
    })


def misure_gioco(sc, t, dt, W, i0, ib):
    """Mano che gioca (da scatola.py): quota nella finestra, secondi dall'inizio della prova,
    movimento tipico delle dita quando la mano è sopra la scatola."""
    if "gioco" not in sc:
        return {c: np.full(len(ib), np.nan) for c in
                ("scatola_quota_gioco", "scatola_gioco_finora", "scatola_dita_sopra")}
    g = sc.gioco.values.astype(float)
    cumulato = np.cumsum(g * dt)
    dita = np.where(sc.sopra_dx.values == 1, sc.dita_dx.values,
                    np.where(sc.sopra_sx.values == 1, sc.dita_sx.values, np.nan))
    return {"scatola_quota_gioco": W.applica(g, np.mean),
            "scatola_gioco_finora": cumulato[ib] - cumulato[np.minimum(i0, ib)],
            "scatola_dita_sopra": W.applica(dita, np.median, minimo=5)}


def modulo_testa(S, F):
    viso = S["viso"]
    if viso is None:
        return pd.DataFrame(index=F.index)
    t = viso.t_s.values
    yaw = viso.testa_yaw.values - np.nanmedian(viso.testa_yaw)
    pitch = viso.testa_pitch.values - np.nanmedian(viso.testa_pitch)
    roll = viso.testa_roll.values - np.nanmedian(viso.testa_roll)
    v_yaw = np.r_[np.nan, np.abs(np.diff(yaw)) / np.maximum(np.diff(t), 1e-3)]
    W = Finestre(t, F.a.values, F.b.values)
    return pd.DataFrame({
        "testa_yaw": W.applica(yaw, np.mean),
        "testa_pitch": W.applica(pitch, np.mean),
        "testa_roll": W.applica(roll, np.mean),
        "testa_yaw_std": W.applica(yaw, np.std),
        "testa_pitch_std": W.applica(pitch, np.std),
        "testa_v_yaw": W.applica(media_mobile(v_yaw, 3), np.mean),
        "testa_quota_girata": W.applica(np.abs(yaw), quota_sopra(SOGLIA_TESTA)),
    })


def modulo_viso(S, F):
    viso = S["viso"]
    if viso is None:
        return pd.DataFrame(index=F.index)
    t = viso.t_s.values
    coppia = lambda nome: ((viso[nome + "Left"] + viso[nome + "Right"]) / 2).values
    W = Finestre(t, F.a.values, F.b.values)
    return pd.DataFrame({
        "viso_ammiccamento": W.applica(coppia("eyeBlink"), quota_sopra(0.5)),
        "viso_sguardo_giu": W.applica(coppia("eyeLookDown"), np.mean),
        "viso_occhi_stretti": W.applica(coppia("eyeSquint"), np.mean),
        "viso_fronte_corrugata": W.applica(coppia("browDown"), np.mean),
        "viso_sopracciglia_su": W.applica(viso.browInnerUp.values, np.mean),
        "viso_bocca_aperta": W.applica(viso.jawOpen.values, np.mean),
        "viso_bocca_aperta_std": W.applica(viso.jawOpen.values, np.std),
        "viso_labbra_strette": W.applica(coppia("mouthPress"), np.mean),
    })


def modulo_audio(S, F):
    base = S["base"]
    wav, tempi = Path(base + ".wav"), leggi(base, "_audio_tempi.csv")
    if not wav.exists() or tempi is None:
        return pd.DataFrame(index=F.index)
    with wave.open(str(wav)) as w:
        freq = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    n = int(0.05 * freq)                                               # blocchi di 50 ms
    k = len(x) // n
    db = 20 * np.log10(np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
    t = np.interp(np.arange(k) * n + n / 2, tempi.campione_iniziale.values, tempi.t_s.values)
    fondo = np.percentile(db, 20)                                      # rumore di fondo della sessione
    W = Finestre(t, F.a.values, F.b.values)
    return pd.DataFrame({
        "audio_db": W.applica(db - fondo, np.mean),
        "audio_db_std": W.applica(db, np.std),
        "audio_quota_suono": W.applica(db - fondo, quota_sopra(10.0)),
    })


def modulo_polso(S, F):
    o = S["orologio"]
    if o is None:
        return pd.DataFrame({c: np.full(len(F), np.nan) for c in
                             ("polso_rotazione", "polso_rotazione_std", "polso_rotazione_p90",
                              "polso_accelerazione", "polso_accelerazione_std")})
    t = o.t_s.values
    gyr = np.linalg.norm(o[["gyr_x", "gyr_y", "gyr_z"]].values, axis=1)
    lin = np.linalg.norm(o[["lin_x", "lin_y", "lin_z"]].values, axis=1)
    W = Finestre(t, F.a.values, F.b.values)
    return pd.DataFrame({
        "polso_rotazione": W.applica(gyr, np.mean, 25),
        "polso_rotazione_std": W.applica(gyr, np.std, 25),
        "polso_rotazione_p90": W.applica(gyr, lambda x: np.percentile(x, 90), 25),
        "polso_accelerazione": W.applica(lin, np.mean, 25),
        "polso_accelerazione_std": W.applica(lin, np.std, 25),
    })


def modulo_battito(S, F):
    b = S["battito"]
    if b is None:
        return pd.DataFrame({"battito_bpm": np.full(len(F), np.nan),
                             "battito_relativo": np.full(len(F), np.nan)})
    b = b[b.bpm > 0].dropna(subset=["bpm"])
    bpm = np.interp(F.b.values, b.t_s.values, b.bpm.values)          # ultimo valore disponibile, ~1 Hz
    lontano = np.abs(b.t_s.values[np.clip(np.searchsorted(b.t_s.values, F.b.values), 0, len(b) - 1)]
                     - F.b.values) > 5
    bpm[lontano] = np.nan
    return pd.DataFrame({"battito_bpm": bpm, "battito_relativo": bpm - b.bpm.median()})


FUNZIONI = {"contesto": modulo_contesto, "esperienza": modulo_esperienza, "corpo": modulo_corpo,
            "profondita": modulo_profondita, "mani": modulo_mani, "scatola": modulo_scatola,
            "testa": modulo_testa,
            "viso": modulo_viso, "audio": modulo_audio, "polso": modulo_polso,
            "battito": modulo_battito}
PREFISSI = {"contesto": "ctx_", "esperienza": "esp_", "corpo": "corpo_", "profondita": "prof_",
            "mani": "mani_", "scatola": "scatola_", "testa": "testa_", "viso": "viso_", "audio": "audio_",
            "polso": "polso_", "battito": "battito_"}


# ----------------------------------------------------------------------------- sessioni

def trova_sessioni(cartella):
    basi = sorted(str(p)[:-len("_prove.csv")] for p in Path(cartella).glob("*_prove.csv")
                  if not p.name.endswith("_misure_prove.csv"))
    return [b for b in basi if Path(b + "_pose.csv").exists()]


def finestre_sessione(base, indice, finestra, passo):
    S = {"base": base, "indice": indice, "prove": leggi(base, "_prove.csv"),
         "posa": leggi(base, "_pose.csv"), "posa3d": leggi(base, "_pose3d_camera.csv"),
         "mani": leggi(base, "_mani.csv"), "viso": leggi(base, "_viso.csv"),
         "scatola": leggi(base, "_scatola.csv"),
         "orologio": leggi(base, "_orologio.csv"), "battito": leggi(base, "_battito.csv"),
         "rapporto": 480 / 640}
    info = Path(base + "_info.json")
    if info.exists():
        larghezza, altezza = json.loads(info.read_text(encoding="utf-8"))["risoluzione"]
        S["rapporto"] = altezza / larghezza
    F = crea_finestre(S["prove"], finestra, passo)
    parti = [F]
    for nome in MODULI:
        parti.append(FUNZIONI[nome](S, F).set_index(F.index))
    return pd.concat(parti, axis=1)


# ----------------------------------------------------------------------------- modelli

class Ritaglia:
    """Taglia ogni misura tra il 1° e il 99° percentile visti in addestramento: per il modello
    lineare, pochi valori estremi in una sessione nuova pesano troppo."""

    def fit(self, X, y=None):
        self.basso_, self.alto_ = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.basso_, self.alto_)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self


def crea_modello(nome):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if nome == "ridge":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                           keep_empty_features=True),
                             Ritaglia(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    if nome == "boosting":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             random_state=0)
    raise ValueError(nome)


def colonne_di(D, moduli):
    return [c for c in D.columns if any(c.startswith(PREFISSI[m]) for m in moduli)]


def valuta(D, moduli, modello):
    """Leave-one-session-out: per ogni sessione, addestra sulle altre e prevede questa."""
    previsto = np.full(len(D), np.nan)
    colonne = colonne_di(D, moduli)
    for s in D.sessione.unique():
        prova = (D.sessione == s).values
        addestra = ~prova
        if modello == "mediana":
            tipica = D[addestra].drop_duplicates(["sessione", "prova"]).groupby("configurazione").durata_s.median()
            trascorso = (D.b - D.t_inizio).values[prova]
            previsto[prova] = np.maximum(D.configurazione[prova].map(tipica).values - trascorso, 0)
        else:
            m = crea_modello(modello)
            m.fit(D.loc[addestra, colonne], D.manca_s[addestra])
            previsto[prova] = np.maximum(m.predict(D.loc[prova, colonne]), 0)
    return previsto


def riassunto(D, previsto):
    err = np.abs(previsto - D.manca_s.values)
    prima_meta = ((D.b - D.t_inizio) < D.durata_s / 2).values
    out = {"MAE": err.mean(), "MAE_prima_meta": err[prima_meta].mean()}
    for s in D.sessione.unique():
        out[f"MAE_{s}"] = err[(D.sessione == s).values].mean()
    return out


# ----------------------------------------------------------------------------- grafici

def grafici(D, previsioni, ablazioni, cartella):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) una sessione: tempo che manca vero e stimato, prova per prova
    s = D.sessione.unique()[-1]
    m = (D.sessione == s).values
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(D.b[m], D.manca_s[m], ".", ms=3, color="#444444", label="vero")
    ax.plot(D.b[m], previsioni["mediana"][m], ".", ms=3, color="#9a9a9a", label="mediana (senza sensori)")
    ax.plot(D.b[m], previsioni["boosting"][m], ".", ms=3, color="#1f6fb4", label="boosting (tutti i moduli)")
    ax.set_xlabel("tempo nella sessione (s)")
    ax.set_ylabel("secondi alla fine della prova")
    ax.set_title(f"{s}: sessione mai vista dal modello")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(cartella / "grafico_sessione.png", dpi=150)
    plt.close(fig)

    # 2) ablazioni: quanto peggiora l'errore togliendo un modulo
    if ablazioni is not None:
        a = ablazioni[ablazioni.prova.str.startswith("senza ")].sort_values("delta_MAE")
        fig, ax = plt.subplots(figsize=(6, 0.35 * len(a) + 1))
        ax.barh(a.prova.str.replace("senza ", ""), a.delta_MAE, color="#1f6fb4", height=0.6)
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_xlabel("variazione dell'errore togliendo il modulo (s)\n> 0: il modulo aiuta")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(cartella / "grafico_ablazioni.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Pipeline 1.0: segnali → tempo che manca alla fine della prova.")
    parser.add_argument("cartella", help="Cartella delle registrazioni (con i file *_prove.csv)")
    parser.add_argument("--senza", nargs="*", default=[], choices=MODULI, help="Moduli da spegnere")
    parser.add_argument("--finestra", type=float, default=FINESTRA)
    parser.add_argument("--passo", type=float, default=PASSO)
    parser.add_argument("--ablazioni", action="store_true", help="Togli/aggiungi un modulo alla volta")
    parser.add_argument("--ricalcola", action="store_true", help="Ricalcola le finestre anche se già salvate")
    args = parser.parse_args()

    cartella = Path(args.cartella)
    uscita = cartella / "pipeline"
    uscita.mkdir(exist_ok=True)
    file_finestre = uscita / f"finestre_{args.finestra:g}s_{args.passo:g}s.csv"
    inizio = time.time()
    if file_finestre.exists() and not args.ricalcola:
        D = pd.read_csv(file_finestre)
        print(f"Finestre lette da {file_finestre.name}")
    else:
        basi = trova_sessioni(cartella)
        tabelle = []
        for k, base in enumerate(basi):
            T = finestre_sessione(base, k, args.finestra, args.passo)
            print(f"  {Path(base).name}: {T.prova.nunique()} prove, {len(T)} finestre")
            tabelle.append(T)
        D = pd.concat(tabelle, ignore_index=True)
        D.to_csv(file_finestre, index=False)
    moduli = [m for m in MODULI if m not in args.senza]
    print(f"{D.sessione.nunique()} sessioni, {D.groupby('sessione').prova.nunique().sum()} prove, "
          f"{len(D)} finestre di {args.finestra:g} s; moduli: {', '.join(moduli)}")
    vuote = [c for c in colonne_di(D, moduli) if D[c].isna().all()]
    if vuote:
        print("ATTENZIONE: colonne senza valori:", vuote)

    previsioni, righe = {}, []
    for modello in ("mediana", "ridge", "boosting"):
        previsioni[modello] = valuta(D, moduli, modello)
        righe.append({"modello": modello, **riassunto(D, previsioni[modello])})
    risultati = pd.DataFrame(righe)
    risultati.to_csv(uscita / "risultati_modelli.csv", index=False, float_format="%.3f")
    P = D[["sessione", "condizione", "prova", "configurazione", "errore_voluto", "durata_s", "a", "b", "manca_s"]].copy()
    for k, v in previsioni.items():
        P[f"previsto_{k}"] = np.round(v, 3)
    P.to_csv(uscita / "previsioni.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nErrore medio assoluto sul tempo che manca (s), sessione mai vista:")
    print(risultati.set_index("modello").round(2).to_string())

    ablazioni = None
    if args.ablazioni:
        riferimento = risultati.set_index("modello").loc["boosting"]
        righe = [{"prova": "tutti", **riferimento.to_dict()}]
        for m in moduli:
            if m == "contesto":
                continue
            righe.append({"prova": f"senza {m}", **riassunto(D, valuta(D, [x for x in moduli if x != m], "boosting"))})
            righe.append({"prova": f"solo contesto + {m}", **riassunto(D, valuta(D, ["contesto", m], "boosting"))})
        righe.append({"prova": "solo contesto", **riassunto(D, valuta(D, ["contesto"], "boosting"))})
        righe.append({"prova": "tutti senza contesto", **riassunto(D, valuta(D, [x for x in moduli if x != "contesto"], "boosting"))})
        ablazioni = pd.DataFrame(righe)
        ablazioni["delta_MAE"] = ablazioni.MAE - riferimento.MAE
        colonne_sess = [c for c in ablazioni.columns if c.startswith("MAE_") and c != "MAE_prima_meta"]
        ablazioni["sessioni_peggiori"] = (ablazioni[colonne_sess].values >
                                          riferimento[colonne_sess].values.astype(float)).sum(1)
        ablazioni.to_csv(uscita / "ablazioni.csv", index=False, float_format="%.3f")
        print("\nStudi ablativi (boosting). delta_MAE > 0: senza quel modulo l'errore cresce;"
              "\nsessioni_peggiori: in quante delle sessioni l'errore è più alto che con tutti i moduli.")
        print(ablazioni[["prova", "MAE", "MAE_prima_meta", "delta_MAE", "sessioni_peggiori"]].round(2).to_string(index=False))

    grafici(D, previsioni, ablazioni, uscita)
    print(f"\nRisultati in {uscita}  ({time.time() - inizio:.0f} s)")


if __name__ == "__main__":
    main()
