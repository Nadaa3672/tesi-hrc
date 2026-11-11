"""Quanto sono stabili nel tempo i punti del corpo stimati da MediaPipe?

Le stime da webcam ogni tanto "sbarellano": un punto salta in un posto sbagliato
per uno o più fotogrammi. Un errore isolato è facile da correggere; molti
fotogrammi sbagliati di seguito sono invece un problema per le analisi successive.
Questo script misura, su una registrazione, quanti errori ci sono, dove e
quanto durano, per poter poi scegliere come correggerli.

Per ogni punto di naso, spalle, gomiti e polsi un fotogramma è "anomalo" se vale
almeno una di queste condizioni:
  1. salto impossibile: il punto si sposta tra due fotogrammi più di quanto
     possa fare un braccio vero (oltre SALTO_MASSIMO larghezze delle spalle al secondo).
     Se entro RAFFICA_MASSIMA fotogrammi c'è un salto "di ritorno" che lo riporta
     vicino a dov'era, sono anomali tutti i fotogrammi tra i due salti (una raffica);
  2. fuori traiettoria: il punto si allontana dalla mediana dei fotogrammi vicini
     (finestra di FINESTRA_MEDIANA fotogrammi) più di una soglia (filtro di Hampel);
  3. osso deformato: nella posa in metri (*_pose3d.csv) la lunghezza del braccio,
     dell'avambraccio o delle spalle cambia di oltre il VARIAZIONE_OSSO rispetto
     alla sua lunghezza tipica. Un osso vero non cambia lunghezza: se cambia,
     uno dei due punti è sbagliato, anche durante un movimento veloce.
Inoltre si contano i fotogrammi in cui MediaPipe stesso dichiara il punto poco
visibile (visibilità < 0,5) e quelli in cui non trova la persona.

Gli errori consecutivi si raggruppano in "raffiche": per ogni punto si conta
quante raffiche durano 1 fotogramma, 2-4, 5-9 e 10 o più.
Nei tratti in cui si sta ferme si misura anche il "tremolio" (quanto si muove
un punto che dovrebbe stare fermo).

Come registrare (premi SPAZIO all'inizio di ogni tratto, Q alla fine):
    python src/acquisizione_pose.py --sessione stabilita --video
    python src/stabilita.py data/<prefisso>_stabilita_pose.csv --segmenti ferma lenti veloci complessi compito

Risultati accanto alla registrazione:
    *_stabilita.csv       una riga per tratto e punto
    *_stabilita.png       traiettorie di gomiti e polsi con gli errori in rosso
    *_scheletro.mp4       (con --video) il video con lo scheletro disegnato:
                          verde = normale, giallo = poco visibile, rosso = anomalo
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PUNTI = {"nose": "naso", "left_shoulder": "spalla sx", "right_shoulder": "spalla dx",
         "left_elbow": "gomito sx", "right_elbow": "gomito dx",
         "left_wrist": "polso sx", "right_wrist": "polso dx"}
OSSA = [  # (punto 1, punto 2, punto a cui si attribuisce l'errore)
    ("left_shoulder", "right_shoulder", ("left_shoulder", "right_shoulder")),
    ("left_shoulder", "left_elbow", ("left_elbow",)),
    ("left_elbow", "left_wrist", ("left_wrist",)),
    ("right_shoulder", "right_elbow", ("right_elbow",)),
    ("right_elbow", "right_wrist", ("right_wrist",)),
]
CONNESSIONI = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
               ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
               ("right_elbow", "right_wrist")]

SALTO_MASSIMO = 12.0       # larghezze delle spalle al secondo (circa 4-5 m/s: più veloce di un gesto vero)
FINESTRA_MEDIANA = 9       # fotogrammi (circa 0,3 s) per la mediana mobile
SOGLIA_FUORI = 0.25        # larghezze delle spalle di distanza dalla mediana (minimo)
SIGMA_FUORI = 6.0          # ... oppure 6 volte la variabilità tipica del punto, se più grande
RAFFICA_MASSIMA = 45       # fotogrammi (1,5 s) entro cui cercare il salto di ritorno
VARIAZIONE_OSSO = 0.25     # 25% di differenza dalla lunghezza tipica dell'osso
SOGLIA_VISIBILITA = 0.5
CLASSI_RAFFICA = [(1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 10 ** 9, "10+")]


# ---------------------------------------------------------------- lettura

def base_sessione(percorso):
    nome = Path(percorso).name
    for suffisso in ("_pose.csv", "_pose3d.csv", ".mp4", "_info.json", "_eventi.csv"):
        if nome.endswith(suffisso):
            return Path(percorso).with_name(nome[: -len(suffisso)])
    return Path(percorso)


def leggi(base):
    posa = pd.read_csv(str(base) + "_pose.csv")
    p3d = Path(str(base) + "_pose3d.csv")
    posa3d = pd.read_csv(p3d) if p3d.exists() else None
    info_file = Path(str(base) + "_info.json")
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    eventi_file = Path(str(base) + "_eventi.csv")
    eventi = pd.read_csv(eventi_file)["t_s"].tolist() if eventi_file.exists() and eventi_file.stat().st_size > 0 else []
    return posa, posa3d, info, eventi


def segmenti(posa, eventi, nomi):
    """Tratti della registrazione separati dagli SPAZIO: [(nome, inizio, fine), ...].
    Se ci sono eventi, il primo SPAZIO segna l'inizio del primo tratto."""
    inizio, fine = float(posa["t_s"].iloc[0]), float(posa["t_s"].iloc[-1]) + 1e-6
    if not eventi:
        return [("intera registrazione", inizio, fine)]
    confini = list(eventi) + [fine]
    risultato = []
    for i in range(len(confini) - 1):
        nome = nomi[i] if nomi and i < len(nomi) else f"tratto {i + 1}"
        risultato.append((nome, confini[i], confini[i + 1]))
    if nomi and len(nomi) != len(risultato):
        print(f"Attenzione: {len(nomi)} nomi di tratti ma {len(risultato)} tratti dagli SPAZIO premuti.")
    return risultato


# ---------------------------------------------------------------- errori

def in_unita_spalle(posa, larghezza, altezza):
    """Coordinate in pixel divise per la larghezza tipica delle spalle (in pixel)."""
    px = lambda nome: np.column_stack([posa[f"{nome}_x"] * larghezza, posa[f"{nome}_y"] * altezza])
    spalle = np.linalg.norm(px("left_shoulder") - px("right_shoulder"), axis=1)
    scala = float(np.median(spalle))
    return {nome: px(nome) / scala for nome in PUNTI}, scala


def raffiche(maschera):
    """Lunghezze dei tratti consecutivi a True."""
    lunghezze, conta = [], 0
    for v in maschera:
        if v:
            conta += 1
        elif conta:
            lunghezze.append(conta)
            conta = 0
    if conta:
        lunghezze.append(conta)
    return lunghezze


def salti_e_raffiche(xy, dt):
    """Fotogrammi anomali per salti impossibili: dal salto di andata al salto di ritorno."""
    vettori = np.diff(xy, axis=0, prepend=np.nan * np.ones((1, 2)))
    velocita = np.linalg.norm(vettori, axis=1) / dt
    salti = np.where(np.nan_to_num(velocita, nan=0) > SALTO_MASSIMO)[0]
    anomalo = np.zeros(len(xy), dtype=bool)
    usati = set()
    for i in salti:
        if i in usati:
            continue
        prima = xy[i - 1] if i > 0 else xy[i]
        ritorno = None
        for j in salti[(salti > i) & (salti <= i + RAFFICA_MASSIMA)]:
            # salto di ritorno: va nella direzione opposta e riporta vicino al punto di partenza
            if (np.dot(vettori[i], vettori[j]) < 0
                    and np.linalg.norm(xy[j] - prima) < 0.5 * np.linalg.norm(vettori[i])):
                ritorno = j
                break
        if ritorno is not None:
            anomalo[i:ritorno] = True
            usati.add(ritorno)
        else:
            anomalo[i] = True
    return anomalo


def anomalie(posa, posa3d, larghezza, altezza):
    """Per ogni punto: un DataFrame con le colonne booleane salto, fuori, osso, poco_visibile, anomalo."""
    coord, scala = in_unita_spalle(posa, larghezza, altezza)
    t = posa["t_s"].to_numpy(dtype=float)
    dt = np.diff(t, prepend=np.nan)
    risultato = {}
    for nome in PUNTI:
        xy = coord[nome]
        salto = salti_e_raffiche(xy, dt)
        mediana = pd.DataFrame(xy).rolling(FINESTRA_MEDIANA, center=True, min_periods=3).median().to_numpy()
        distanza = np.linalg.norm(xy - mediana, axis=1)
        sigma = 1.4826 * np.nanmedian(np.abs(distanza - np.nanmedian(distanza)))
        fuori = distanza > max(SOGLIA_FUORI, SIGMA_FUORI * sigma)
        poco_visibile = posa[f"{nome}_vis"].to_numpy() < SOGLIA_VISIBILITA
        risultato[nome] = pd.DataFrame({"t_s": t, "salto": salto, "fuori": fuori,
                                        "osso": np.zeros(len(t), dtype=bool), "poco_visibile": poco_visibile})
    if posa3d is not None:
        p3 = posa.set_index("frame")[[]].join(posa3d.set_index("frame"), how="left")
        for a, b, colpevoli in OSSA:
            lung = np.linalg.norm(p3[[f"{a}_x", f"{a}_y", f"{a}_z"]].to_numpy()
                                  - p3[[f"{b}_x", f"{b}_y", f"{b}_z"]].to_numpy(), axis=1)
            tipica = np.nanmedian(lung)
            deformato = np.nan_to_num(np.abs(lung - tipica) > VARIAZIONE_OSSO * tipica, nan=False).astype(bool)
            # di chi è la colpa? Se uno dei due estremi è già anomalo per salto o traiettoria, è lui;
            # altrimenti si attribuisce al punto più lontano dal busto (gomito per il braccio, polso per l'avambraccio)
            gia_a = (risultato[a]["salto"] | risultato[a]["fuori"]).to_numpy()
            gia_b = (risultato[b]["salto"] | risultato[b]["fuori"]).to_numpy()
            spiegato = gia_a | gia_b
            for c in colpevoli:
                risultato[c]["osso"] |= deformato & ~spiegato
    for tabella in risultato.values():
        tabella["anomalo"] = tabella["salto"] | tabella["fuori"] | tabella["osso"]
    return risultato, coord, scala


def tremolio(coord, maschera, scala_px, scala_metri=None):
    """Deviazione standard della posizione in un tratto fermo, in pixel (e in cm se nota la scala)."""
    risultato = {}
    for nome, xy in coord.items():
        parte = xy[maschera]
        if len(parte) < 10:
            continue
        sd = float(np.sqrt(np.nanvar(parte[:, 0]) + np.nanvar(parte[:, 1])))  # in larghezze di spalle
        risultato[nome] = (sd * scala_px, sd * scala_metri * 100 if scala_metri else None)
    return risultato


# ---------------------------------------------------------------- riassunto

def riassunto(posa, errori, coord, scala_px, scala_metri, tratti, fotogrammi_totali):
    righe = []
    for nome_tratto, inizio, fine in tratti:
        dentro = ((posa["t_s"] >= inizio) & (posa["t_s"] < fine)).to_numpy()
        durata = fine - inizio
        attesi = durata * (fotogrammi_totali / (posa["t_s"].iloc[-1] - posa["t_s"].iloc[0])) if fotogrammi_totali else None
        senza_persona = max(0.0, 100 * (1 - dentro.sum() / attesi)) if attesi else None
        fermo = tremolio(coord, dentro, scala_px, scala_metri) if nome_tratto.lower().startswith("ferm") else {}
        for nome, tab in errori.items():
            parte = tab[dentro]
            lunghezze = raffiche(parte["anomalo"].to_numpy())
            riga = {"tratto": nome_tratto, "punto": PUNTI[nome], "durata_s": round(durata, 1),
                    "fotogrammi": int(dentro.sum()),
                    "senza_persona_%": round(senza_persona, 1) if senza_persona is not None else None,
                    "poco_visibile_%": round(100 * parte["poco_visibile"].mean(), 1),
                    "anomali_%": round(100 * parte["anomalo"].mean(), 2),
                    "salti": int(parte["salto"].sum()), "fuori_traiettoria": int(parte["fuori"].sum()),
                    "ossa_deformate": int(parte["osso"].sum()),
                    "raffiche_al_minuto": round(len(lunghezze) / (durata / 60), 2) if durata > 0 else None,
                    "raffica_piu_lunga": max(lunghezze) if lunghezze else 0}
            for minimo, massimo, etichetta in CLASSI_RAFFICA:
                riga[f"raffiche_{etichetta}"] = sum(minimo <= l <= massimo for l in lunghezze)
            anomali = parte["anomalo"].to_numpy()
            if anomali.any():
                riga["anomali_con_vis_bassa_%"] = round(100 * parte["poco_visibile"].to_numpy()[anomali].mean(), 1)
            if nome in fermo:
                riga["tremolio_px"] = round(fermo[nome][0], 2)
                if fermo[nome][1] is not None:
                    riga["tremolio_cm"] = round(fermo[nome][1], 2)
            righe.append(riga)
    return pd.DataFrame(righe)


# ---------------------------------------------------------------- grafici e video

def grafico(errori, coord, tratti, uscita, titolo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nomi = ["left_elbow", "right_elbow", "left_wrist", "right_wrist"]
    fig, assi = plt.subplots(len(nomi), 1, figsize=(13, 2.4 * len(nomi)), sharex=True)
    for asse, nome in zip(assi, nomi):
        tab, xy = errori[nome], coord[nome]
        t = tab["t_s"].to_numpy()
        for k, (etichetta, colore) in enumerate((("x", "#555555"), ("y", "#9a9a9a"))):
            asse.plot(t, xy[:, k], color=colore, linewidth=0.9, label=etichetta)
            asse.scatter(t[tab["anomalo"]], xy[tab["anomalo"].to_numpy(), k], color="#d62728", s=10, zorder=3)
        poco = tab["poco_visibile"].to_numpy()
        asse.fill_between(t, 0, 1, where=poco, transform=asse.get_xaxis_transform(), color="#f2c14e", alpha=0.25, linewidth=0)
        for nome_tratto, inizio, _ in tratti:
            asse.axvline(inizio, color="#1f77b4", linewidth=0.8, alpha=0.6)
        asse.set_ylabel(PUNTI[nome] + "\n(larghezze spalle)", fontsize=9)
        asse.legend(loc="upper right", fontsize=8)
    for nome_tratto, inizio, _ in tratti:
        assi[0].text(inizio, 1.02, nome_tratto, transform=assi[0].get_xaxis_transform(), fontsize=8, color="#1f77b4")
    assi[-1].set_xlabel("tempo (s)")
    fig.suptitle(titolo + "\nrosso = fotogramma anomalo, giallo = MediaPipe lo dichiara poco visibile", fontsize=11)
    fig.tight_layout()
    fig.savefig(uscita, dpi=110)
    plt.close(fig)


def video_scheletro(video, posa, errori, tratti, uscita):
    import cv2
    filmato = cv2.VideoCapture(str(video))
    if not filmato.isOpened():
        print(f"Non riesco ad aprire {video}: salto il video con lo scheletro.")
        return
    fps = filmato.get(cv2.CAP_PROP_FPS) or 30
    larghezza, altezza = int(filmato.get(cv2.CAP_PROP_FRAME_WIDTH)), int(filmato.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scrittore = cv2.VideoWriter(str(uscita), cv2.VideoWriter_fourcc(*"mp4v"), fps, (larghezza, altezza))
    righe = {int(f): i for i, f in enumerate(posa["frame"])}
    frame = 0
    while True:
        ok, immagine = filmato.read()
        if not ok:
            break
        i = righe.get(frame)
        if i is not None:
            pixel = {n: (int(posa[f"{n}_x"].iat[i] * larghezza), int(posa[f"{n}_y"].iat[i] * altezza)) for n in PUNTI}
            colore = {}
            for n in PUNTI:
                if errori[n]["anomalo"].iat[i]:
                    colore[n] = (40, 40, 220)       # rosso (OpenCV usa BGR)
                elif errori[n]["poco_visibile"].iat[i]:
                    colore[n] = (60, 200, 240)      # giallo
                else:
                    colore[n] = (80, 200, 80)       # verde
            for a, b in CONNESSIONI:
                cv2.line(immagine, pixel[a], pixel[b], (230, 230, 230), 2)
            for n, (x, y) in pixel.items():
                cv2.circle(immagine, (x, y), 6, colore[n], -1)
            t = posa["t_s"].iat[i]
            tratto = next((nome for nome, ini, fin in tratti if ini <= t < fin), "")
            cv2.putText(immagine, f"{t:6.2f} s  {tratto}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        scrittore.write(immagine)
        frame += 1
    filmato.release()
    scrittore.release()


# ---------------------------------------------------------------- programma

def main():
    parser = argparse.ArgumentParser(description="Stabilità nel tempo dei punti del corpo stimati da MediaPipe.")
    parser.add_argument("sessione", help="Un file della sessione, es. data/20261111_101500_stabilita_pose.csv")
    parser.add_argument("--segmenti", nargs="*", default=[],
                        help="Nomi dei tratti separati dagli SPAZIO, es. ferma lenti veloci complessi compito")
    parser.add_argument("--video", action="store_true", help="Crea anche il video con lo scheletro disegnato")
    args = parser.parse_args()

    base = base_sessione(args.sessione)
    posa, posa3d, info, eventi = leggi(base)
    larghezza, altezza = info.get("risoluzione", [640, 480])
    tratti = segmenti(posa, eventi, args.segmenti)
    errori, coord, scala_px = anomalie(posa, posa3d, larghezza, altezza)
    scala_metri = None
    if posa3d is not None:
        sx = posa3d[["left_shoulder_x", "left_shoulder_y", "left_shoulder_z"]].to_numpy()
        dx = posa3d[["right_shoulder_x", "right_shoulder_y", "right_shoulder_z"]].to_numpy()
        scala_metri = float(np.median(np.linalg.norm(sx - dx, axis=1)))

    tabella = riassunto(posa, errori, coord, scala_px, scala_metri, tratti, info.get("frame_totali"))
    tabella.to_csv(str(base) + "_stabilita.csv", index=False)
    grafico(errori, coord, tratti, str(base) + "_stabilita.png", Path(base).name)

    pd.set_option("display.width", 200)
    colonne = ["tratto", "punto", "poco_visibile_%", "anomali_%", "raffiche_al_minuto", "raffica_piu_lunga",
               "raffiche_1", "raffiche_2-4", "raffiche_5-9", "raffiche_10+"]
    colonne += [c for c in ("tremolio_px", "tremolio_cm") if c in tabella.columns]
    print(f"\n{Path(base).name}: {len(posa)} fotogrammi con la persona"
          + (f" su {info['frame_totali']}" if info.get("frame_totali") else "")
          + f"; spalle larghe circa {scala_px:.0f} px" + (f" ({scala_metri * 100:.0f} cm)" if scala_metri else ""))
    if posa3d is None:
        print("Manca *_pose3d.csv: il controllo delle ossa deformate non è stato fatto.")
    print(tabella[colonne].to_string(index=False))
    print(f"\nRisultati: {base}_stabilita.csv e {base}_stabilita.png")

    if args.video:
        video = Path(str(base) + ".mp4")
        if video.exists():
            print("Creo il video con lo scheletro...")
            video_scheletro(video, posa, errori, tratti, str(base) + "_scheletro.mp4")
            print(f"Video: {base}_scheletro.mp4")
        else:
            print(f"Non trovo {video.name}: registra con --video per avere il video con lo scheletro.")


if __name__ == "__main__":
    main()
