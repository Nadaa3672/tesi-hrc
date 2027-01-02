"""Task con i blocchetti: dov'è la scatola e quando una mano ci sta sopra.

Per ogni sessione (serve la RealSense, con le immagini di profondità salvate):

 1. TROVA LA SCATOLA nell'immagine. Fa la mediana di 40 fotogrammi presi durante le prove:
    la persona si muove e sparisce, la scatola (ferma) resta. Poi cerca la zona color legno
    più grande nella metà bassa dell'immagine (la faccia della scatola rivolta alla camera).
    Lati e bordo in basso vengono da lì; il bordo in alto si ricava dalla larghezza
    (altezza = RAPPORTO_ALTEZZA × larghezza, misurato sulle sessioni con buona luce),
    perché con poca luce la parte alta si confonde con lo sfondo.
    Distanza della scatola dalla camera: mediana della profondità sulla sua faccia.
 2. MANO SOPRA LA SCATOLA. Nell'immagine una mano "sopra" la scatola e una mano appoggiata
    al tavolo DIETRO la scatola finiscono nello stesso punto (sopra il bordo alto). La
    differenza si vede con la profondità: verificato il 28/12 su distrazione2 (1500 mani in
    quella zona) che la distanza mano − faccia della scatola ha due gruppi, 0–150 mm (mano
    sopra la scatola) e 200–500 mm (mano dietro, sul tavolo o verso il corpo).
    Una mano conta come "sopra la scatola" se il centro del palmo (media dei punti 0, 5, 9,
    13, 17 del modello delle mani) è nella colonna della scatola (con un margine del 10%
    della larghezza ai lati, fino a 0,8 larghezze sopra il bordo alto) e la sua distanza è
    tra −50 e +175 mm da quella della faccia della scatola.
 3. Ogni mano trovata viene assegnata al polso del corpo più vicino (destra o sinistra).
    Gli episodi "sopra la scatola" si ripuliscono: buchi fino a 0,2 s riempiti, episodi più
    corti di 0,2 s tolti.

 4. MANO CHE GIOCA. Mentre la mano è sopra la scatola, si misura quanto si muovono le dita
    rispetto al palmo (punte delle 5 dita, in "misure di mano" = distanza tra il polso e la
    base del medio, al secondo) e quanto si sposta il palmo (in larghezze della scatola al
    secondo). "Gioco" = dita che si muovono (> SOGLIA_DITA) con il palmo quasi fermo
    (< SOGLIA_PALMO): la mano cerca di far entrare il blocchetto o lo sistema.
    Soglie provate il 28/12 anche a metà e al doppio: le conclusioni non cambiano.
    Questa parte non rilegge la profondità: se *_scatola.csv c'è già, ricalcola solo le dita
    (in pochi secondi). --ricalcola rifà tutto.

Scrive accanto alla sessione:
    *_scatola.csv            per ogni fotogramma: sopra_dx, sopra_sx, sopra (una delle due),
                             dz_dx, dz_sx (mm, distanza della mano − faccia della scatola),
                             dita_dx, dita_sx, palmo_dx, palmo_sx, gioco_dx, gioco_sx, gioco
    *_scatola.json           posizione della scatola nell'immagine e distanza dalla camera
    *_scatola_controllo.jpg  immagine mediana con il rettangolo della scatola: da guardare

Uso:
    python src/scatola.py C:\\datiTesi\\registrazioni\\<prefisso> [altri prefissi ...] [--ricalcola]
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LARGHEZZA_TIPICA = 166      # px: larghezza della faccia della scatola nelle sessioni di dicembre (162–168)
RAPPORTO_ALTEZZA = 0.58      # altezza/larghezza della faccia della scatola (mediana di 5 sessioni: 0,57–0,59)
MARGINE_LATI = 0.10          # frazione della larghezza aggiunta a destra e a sinistra
SOPRA_MAX = 0.8              # quanto sopra il bordo alto (in larghezze) può stare la mano
DZ_MIN, DZ_MAX = -50, 175    # mm rispetto alla faccia della scatola
PUNTI_PALMO = (0, 5, 9, 13, 17)
SOGLIA_DITA = 1.0            # misure di mano al secondo
SOGLIA_PALMO = 0.6           # larghezze della scatola al secondo
EPISODIO_MIN_S = 0.2
BUCO_MAX_S = 0.2


def immagine_mediana(base, prove, tempi, n=40):
    ts = np.linspace(prove.t_inizio.min(), prove.t_fine.max(), n)
    fotogrammi = tempi.frame.values[np.clip(np.searchsorted(tempi.t_s.values, ts), 0, len(tempi) - 1)]
    video = cv2.VideoCapture(base + ".mp4")
    immagini = []
    for f in fotogrammi:
        video.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = video.read()
        if ok:
            immagini.append(im)
    return np.median(np.stack(immagini), 0).astype(np.uint8), fotogrammi


def trova_scatola(mediana):
    hsv = cv2.cvtColor(mediana, cv2.COLOR_BGR2HSV)
    legno = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 22) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 120))
    legno = legno.astype(np.uint8)
    legno[: mediana.shape[0] // 2] = 0
    legno = cv2.morphologyEx(legno, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stat, _ = cv2.connectedComponentsWithStats(legno)
    if n < 2:
        raise SystemExit("Scatola non trovata: guarda l'immagine mediana.")
    k = 1 + int(np.argmax(stat[1:, 4]))
    x, y, w, h, _ = stat[k]
    basso = int(y + h)
    if w > 1.2 * LARGHEZZA_TIPICA:
        # i blocchetti appoggiati accanto alla scatola si sono uniti alla zona color legno
        # (distrazione3, 31/12: larghezza 295 px). La scatola è sempre a sinistra dei
        # blocchetti nell'immagine: si tiene il bordo sinistro e la larghezza tipica.
        print(f"ATTENZIONE: zona color legno larga {w} px (tipica {LARGHEZZA_TIPICA}): "
              "probabilmente comprende i blocchetti. Tengo il bordo sinistro e la larghezza tipica: "
              "guarda l'immagine di controllo.")
        w = LARGHEZZA_TIPICA
    return {"x": int(x), "larghezza": int(w), "basso": basso,
            "alto": int(round(basso - RAPPORTO_ALTEZZA * w)), "altezza_trovata": int(h)}


def distanza_scatola(cartella_prof, fotogrammi, s):
    pezzi = []
    for f in fotogrammi[::2]:
        d = cv2.imread(str(cartella_prof / f"{int(f):06d}.png"), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        y0 = int(s["alto"] + 0.3 * (s["basso"] - s["alto"]))
        pezzi.append(d[y0:s["basso"] - 5, s["x"] + 10:s["x"] + s["larghezza"] - 10].astype(float).ravel())
    v = np.concatenate(pezzi)
    return float(np.median(v[v > 0]))


def tratti(x):
    """Inizio, fine (esclusa) e valore di ogni tratto di valori uguali consecutivi."""
    cambi = np.flatnonzero(np.diff(x.astype(int))) + 1
    inizi = np.r_[0, cambi]
    fini = np.r_[cambi, len(x)]
    return inizi, fini, x[inizi]


def ripulisci(sopra, fps):
    """Riempie i buchi brevi tra due tratti "sopra" e poi toglie i tratti "sopra" brevi."""
    x = np.asarray(sopra, bool).copy()
    if not len(x):
        return x
    buco, minimo = int(round(BUCO_MAX_S * fps)), int(round(EPISODIO_MIN_S * fps))
    inizi, fini, valori = tratti(x)
    for i, f, v in zip(inizi, fini, valori):
        if not v and i > 0 and f < len(x) and f - i <= buco:
            x[i:f] = True
    inizi, fini, valori = tratti(x)
    for i, f, v in zip(inizi, fini, valori):
        if v and f - i < minimo:
            x[i:f] = False
    return x


def assegna_lato(mani, posa, r):
    """Ogni mano trovata va al polso del corpo più vicino (destro o sinistro)."""
    polsi = posa.set_index("frame")[["right_wrist_x", "right_wrist_y", "left_wrist_x", "left_wrist_y"]]
    m = mani.join(polsi, on="frame", how="inner").reset_index(drop=True)
    d_dx = np.hypot(m.p0_x - m.right_wrist_x, (m.p0_y - m.right_wrist_y) * r)
    d_sx = np.hypot(m.p0_x - m.left_wrist_x, (m.p0_y - m.left_wrist_y) * r)
    m["lato"] = np.where(d_dx <= d_sx, "dx", "sx")
    return m


def aggiungi_dita(out, m, larghezza_scatola, larghezza_im, altezza_im):
    """Movimento delle dita e del palmo per ogni fotogramma, e "gioco" sopra la scatola."""
    for lato in ("dx", "sx"):
        h = m[m.lato == lato].sort_values("frame").drop_duplicates("frame")
        punto = lambda k: np.column_stack([h[f"p{k}_x"] * larghezza_im, h[f"p{k}_y"] * altezza_im])
        misura = np.linalg.norm(punto(9) - punto(0), axis=1)
        punte = np.stack([(punto(k) - punto(0)) / misura[:, None] for k in (4, 8, 12, 16, 20)], 1)
        palmo = np.mean([punto(k) for k in PUNTI_PALMO], 0)
        dt = np.maximum(np.diff(h.t_s.values), 1e-3)
        di_seguito = np.diff(h.frame.values) <= 2                  # niente velocità attraverso i buchi
        dita = np.r_[np.nan, np.where(di_seguito, np.linalg.norm(np.diff(punte, axis=0), axis=2).mean(1) / dt, np.nan)]
        v_palmo = np.r_[np.nan, np.where(di_seguito, np.linalg.norm(np.diff(palmo, axis=0), axis=1) / dt, np.nan)]
        dita = pd.Series(dita).rolling(5, center=True, min_periods=3).median().values
        h = h.assign(dita=dita, palmo=v_palmo / larghezza_scatola).set_index("frame")
        out[f"dita_{lato}"] = out.frame.map(h.dita).round(3)
        out[f"palmo_{lato}"] = out.frame.map(h.palmo).round(3)
        out[f"gioco_{lato}"] = ((out[f"sopra_{lato}"] == 1) & (out[f"dita_{lato}"] > SOGLIA_DITA)
                                & (out[f"palmo_{lato}"] < SOGLIA_PALMO)).astype(int)
    out["gioco"] = (out.gioco_dx | out.gioco_sx).astype(int)
    return out


def elabora(base, ricalcola=False):
    base = str(Path(base)).removesuffix(".mp4")
    nome = Path(base).name
    prove, tempi = pd.read_csv(base + "_prove.csv"), pd.read_csv(base + "_tempi.csv")
    mani, posa = pd.read_csv(base + "_mani.csv"), pd.read_csv(base + "_pose.csv")
    larghezza_im, altezza_im = 640, 480
    info = Path(base + "_info.json")
    if info.exists():
        larghezza_im, altezza_im = json.loads(info.read_text(encoding="utf-8"))["risoluzione"]
    m = assegna_lato(mani, posa, altezza_im / larghezza_im)
    inizio = time.time()
    file_csv, file_json = Path(base + "_scatola.csv"), Path(base + "_scatola.json")

    if file_csv.exists() and file_json.exists() and not ricalcola:
        s = json.loads(file_json.read_text(encoding="utf-8"))
        out = pd.read_csv(file_csv)[["frame", "t_s", "dz_dx", "dz_sx", "sopra_dx", "sopra_sx", "sopra"]]
        print(f"{nome}: mano sopra la scatola già calcolata, aggiorno solo le dita.")
    else:
        cartella_prof = Path(base + "_profondita")
        if not cartella_prof.is_dir():
            print(f"{nome}: manca la cartella della profondità, salto.")
            return
        mediana, fotogrammi = immagine_mediana(base, prove, tempi)
        s = trova_scatola(mediana)
        s["distanza_mm"] = distanza_scatola(cartella_prof, fotogrammi, s)
        controllo = mediana.copy()
        cv2.rectangle(controllo, (s["x"], s["alto"]), (s["x"] + s["larghezza"], s["basso"]), (0, 0, 255), 2)
        cv2.imwrite(base + "_scatola_controllo.jpg", controllo)

        cx = m[[f"p{k}_x" for k in PUNTI_PALMO]].mean(1).values * larghezza_im
        cy = m[[f"p{k}_y" for k in PUNTI_PALMO]].mean(1).values * altezza_im
        w = s["larghezza"]
        colonna = ((cx >= s["x"] - MARGINE_LATI * w) & (cx <= s["x"] + (1 + MARGINE_LATI) * w)
                   & (cy >= s["alto"] - SOPRA_MAX * w) & (cy <= s["alto"] + 0.05 * w))

        dz = np.full(len(m), np.nan)
        ultima, d = None, None
        for i in np.where(colonna)[0]:                 # m è in ordine di fotogramma: ogni immagine si legge una volta
            if m.frame[i] != ultima:
                ultima = m.frame[i]
                d = cv2.imread(str(cartella_prof / f"{int(ultima):06d}.png"), cv2.IMREAD_UNCHANGED)
            if d is None:
                continue
            x, y = int(cx[i]), int(cy[i])
            pezzo = d[max(0, y - 3):y + 4, max(0, x - 3):x + 4].astype(float)
            pezzo = pezzo[pezzo > 0]
            if len(pezzo):
                dz[i] = np.median(pezzo) - s["distanza_mm"]
        m["dz"] = dz
        m["sopra"] = colonna & (dz >= DZ_MIN) & (dz <= DZ_MAX)

        out = posa[["frame", "t_s"]].copy()
        fps = 1 / np.median(np.diff(out.t_s.values))
        for lato in ("dx", "sx"):
            h = m[m.lato == lato].sort_values("sopra", ascending=False).drop_duplicates("frame")
            h = h.set_index("frame")
            out[f"dz_{lato}"] = out.frame.map(h.dz).round(0)
            grezzo = out.frame.map(h.sopra.astype(float)).fillna(0).values > 0
            out[f"sopra_{lato}"] = ripulisci(grezzo, fps).astype(int)
        out["sopra"] = (out.sopra_dx | out.sopra_sx).astype(int)
        s["fotogrammi_con_mano_nella_colonna"] = int(colonna.sum())

    out = aggiungi_dita(out, m, s["larghezza"], larghezza_im, altezza_im)
    out.to_csv(file_csv, index=False)
    nelle_prove = np.any([(out.t_s >= a) & (out.t_s <= b) for a, b in zip(prove.t_inizio, prove.t_fine)], 0)
    s["quota_sopra_durante_le_prove"] = round(float(out.sopra[nelle_prove].mean()), 3)
    s["quota_gioco_durante_le_prove"] = round(float(out.gioco[nelle_prove].mean()), 3)
    file_json.write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(f"{nome}: scatola x {s['x']}–{s['x'] + s['larghezza']}, y {s['alto']}–{s['basso']}, "
          f"a {s['distanza_mm']:.0f} mm; durante le prove mano sopra la scatola "
          f"{100 * s['quota_sopra_durante_le_prove']:.0f}% del tempo, mano che gioca "
          f"{100 * s['quota_gioco_durante_le_prove']:.0f}% ({time.time() - inizio:.0f} s)")


def main():
    parser = argparse.ArgumentParser(description="Posizione della scatola e mano sopra la scatola.")
    parser.add_argument("sessioni", nargs="+")
    parser.add_argument("--ricalcola", action="store_true",
                        help="Rifà anche la scatola e la mano sopra la scatola (rilegge la profondità)")
    args = parser.parse_args()
    for base in args.sessioni:
        elabora(base, args.ricalcola)


if __name__ == "__main__":
    main()
