"""Quanto sono stabili nel tempo i punti del corpo stimati da MediaPipe?

Le stime da webcam ogni tanto "sbarellano". Ci interessano due tipi di errore:
  - SCATTI: il punto salta in un posto sbagliato per pochi fotogrammi e poi torna.
    Si trovano guardando solo la traiettoria del punto:
      a) salto impossibile: tra due fotogrammi il punto si sposta più velocemente di un
         braccio vero (oltre SALTO_MASSIMO larghezze delle spalle al secondo); se entro
         RAFFICA_MASSIMA fotogrammi c'è il salto "di ritorno", tutti i fotogrammi in mezzo
         sono anomali;
      b) fuori traiettoria: il punto si allontana dalla mediana dei fotogrammi vicini
         (FINESTRA_MEDIANA fotogrammi) di oltre SOGLIA_FUORI larghezze delle spalle.
  - ERRORI DI POSIZIONE dei polsi: il polso resta per più fotogrammi in un posto
    sbagliato (per esempio sul petto mentre la mano è davanti al viso). Dalla sola
    traiettoria non si vedono, perché non ci sono salti. Si trovano con una seconda
    stima indipendente: il modello delle mani di MediaPipe (*_mani.csv, creato da
    estrai_da_video.py). Se il modello delle mani vede una mano e il polso del corpo
    è lontano da tutte le mani viste (oltre DISACCORDO_MANI larghezze delle spalle),
    il polso del corpo è sbagliato.
Un fotogramma è "anomalo" se ha uno scatto o un errore di posizione. Gli anomali
consecutivi si raggruppano in "raffiche" (1, 2-4, 5-9, 10 o più fotogrammi).

Si contano anche i fotogrammi in cui MediaPipe dichiara il punto poco visibile
(visibilità < 0,5) e, nei tratti in cui si sta ferme, il tremolio (quanto si muove
un punto che dovrebbe stare fermo). I primi e gli ultimi MARGINE_TRATTO secondi di ogni
tratto non entrano nel riassunto: sono i passaggi da un tratto all'altro.

Se c'è *_mani.csv, lo script verifica anche quanto i controlli "senza riferimento"
(scatti, visibilità dichiarata) trovano gli errori indicati dal modello delle mani.

Come registrare (SPAZIO all'inizio di ogni tratto, Q subito dopo l'ultimo):
    python src/acquisizione_pose.py --sessione stabilita --video
    python src/estrai_da_video.py data/<prefisso>_stabilita.mp4
    python src/stabilita.py data/<prefisso>_stabilita_pose.csv --segmenti ferma lenti veloci complessi --video

Risultati accanto alla registrazione:
    *_stabilita.csv       una riga per tratto e punto
    *_stabilita.png       traiettorie di gomiti e polsi con gli anomali in rosso
    *_scheletro.mp4       (con --video) il video con lo scheletro disegnato:
                          verde = normale, giallo = poco visibile, rosso = anomalo,
                          cerchio azzurro = polso secondo il modello delle mani
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PUNTI = {"nose": "naso", "left_shoulder": "spalla sx", "right_shoulder": "spalla dx",
         "left_elbow": "gomito sx", "right_elbow": "gomito dx",
         "left_wrist": "polso sx", "right_wrist": "polso dx"}
POLSI = ("left_wrist", "right_wrist")
CONNESSIONI = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
               ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
               ("right_elbow", "right_wrist")]

# Soglie tarate l'11/11/2026 sulle due prime registrazioni, usando il modello delle mani
# come riferimento: con questi valori quasi tutti gli scatti segnalati sono errori veri.
SALTO_MASSIMO = 30.0       # larghezze delle spalle al secondo (circa 10 m/s: impossibile per un braccio)
FINESTRA_MEDIANA = 9       # fotogrammi per la mediana mobile
SOGLIA_FUORI = 0.4         # larghezze delle spalle di distanza dalla mediana
RAFFICA_MASSIMA = 45       # fotogrammi entro cui cercare il salto di ritorno
DISACCORDO_MANI = 0.5      # larghezze delle spalle: polso del corpo lontano da ogni mano vista
ACCORDO_MANI = 0.25        # larghezze delle spalle: entro questa distanza il polso è confermato
SOGLIA_VISIBILITA = 0.5
MARGINE_TRATTO = 2.0       # secondi esclusi all'inizio e alla fine di ogni tratto
FPS_MINIMI = 24            # sotto questo valore la registrazione è a scatti (spesso per poca luce)
CLASSI_RAFFICA = [(1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 10 ** 9, "10+")]


# ---------------------------------------------------------------- lettura

def base_sessione(percorso):
    nome = Path(percorso).name
    for suffisso in ("_pose.csv", "_pose3d.csv", "_mani.csv", ".mp4", "_info.json", "_eventi.csv"):
        if nome.endswith(suffisso):
            return Path(percorso).with_name(nome[: -len(suffisso)])
    return Path(percorso)


def leggi_se_esiste(percorso):
    percorso = Path(percorso)
    return pd.read_csv(percorso) if percorso.exists() and percorso.stat().st_size > 0 else None


def leggi(base):
    posa = pd.read_csv(str(base) + "_pose.csv")
    info_file = Path(str(base) + "_info.json")
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    eventi = leggi_se_esiste(str(base) + "_eventi.csv")
    return {"posa": posa,
            "posa3d": leggi_se_esiste(str(base) + "_pose3d.csv"),
            "mani": leggi_se_esiste(str(base) + "_mani.csv"),
            "info": info,
            "eventi": eventi["t_s"].tolist() if eventi is not None else []}


def segmenti(posa, eventi, nomi):
    """Tratti della registrazione separati dagli SPAZIO: [(nome, inizio, fine), ...].
    Il primo SPAZIO segna l'inizio del primo tratto; tratti di meno di 3 s (per esempio
    uno SPAZIO premuto per errore alla fine) vengono ignorati."""
    inizio, fine = float(posa["t_s"].iloc[0]), float(posa["t_s"].iloc[-1]) + 1e-6
    if not eventi:
        return [("intera registrazione", inizio, fine)]
    confini = list(eventi) + [fine]
    tratti = [(confini[i], confini[i + 1]) for i in range(len(confini) - 1) if confini[i + 1] - confini[i] >= 3]
    if nomi and len(nomi) != len(tratti):
        print(f"Attenzione: {len(nomi)} nomi di tratti ma {len(tratti)} tratti dagli SPAZIO premuti.")
    return [(nomi[i] if nomi and i < len(nomi) else f"tratto {i + 1}", a, b) for i, (a, b) in enumerate(tratti)]


# ---------------------------------------------------------------- errori

def in_unita_spalle(posa, larghezza, altezza):
    """Coordinate in pixel divise per la larghezza tipica delle spalle (in pixel)."""
    px = lambda nome: np.column_stack([posa[f"{nome}_x"] * larghezza, posa[f"{nome}_y"] * altezza])
    scala = float(np.median(np.linalg.norm(px("left_shoulder") - px("right_shoulder"), axis=1)))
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


def confronto_mani(posa, mani, larghezza, altezza, scala_px):
    """Per ciascun polso del corpo, fotogramma per fotogramma: confermato, disaccordo, mani_viste.
    Le mani si abbinano ai polsi per vicinanza, non per etichetta destra/sinistra."""
    n = len(posa)
    risultato = {lato: (np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)) for lato in POLSI}
    if mani is None or mani.empty:
        return risultato
    per_frame = {f: g[["p0_x", "p0_y"]].to_numpy() * [larghezza, altezza] for f, g in mani.groupby("frame")}
    polsi = {lato: np.column_stack([posa[f"{lato}_x"] * larghezza, posa[f"{lato}_y"] * altezza]) for lato in POLSI}
    for i, f in enumerate(posa["frame"].to_numpy()):
        mani_qui = per_frame.get(f)
        if mani_qui is None:
            continue
        distanze = {lato: np.linalg.norm(mani_qui - polsi[lato][i], axis=1) / scala_px for lato in POLSI}
        for lato in POLSI:
            altro = "right_wrist" if lato == "left_wrist" else "left_wrist"
            confermato, disaccordo, viste = risultato[lato]
            viste[i] = True
            if distanze[lato].min() <= ACCORDO_MANI:
                confermato[i] = True
            elif distanze[lato].min() > DISACCORDO_MANI:
                # sbagliato se c'è una mano vista che non è quella dell'altro polso
                disaccordo[i] = bool((distanze[altro] > ACCORDO_MANI).any())
    return risultato


def anomalie(posa, larghezza, altezza, mani=None):
    """Per ogni punto: DataFrame con le colonne scatto, poco_visibile, mani_*, anomalo."""
    coord, scala = in_unita_spalle(posa, larghezza, altezza)
    t = posa["t_s"].to_numpy(dtype=float)
    dt = np.diff(t, prepend=np.nan)
    risultato = {}
    for nome in PUNTI:
        xy = coord[nome]
        mediana = pd.DataFrame(xy).rolling(FINESTRA_MEDIANA, center=True, min_periods=3).median().to_numpy()
        fuori = np.linalg.norm(xy - mediana, axis=1) > SOGLIA_FUORI
        risultato[nome] = pd.DataFrame({
            "t_s": t, "scatto": salti_e_raffiche(xy, dt) | fuori,
            "poco_visibile": posa[f"{nome}_vis"].to_numpy() < SOGLIA_VISIBILITA,
            "mani_confermano": False, "mani_disaccordo": False, "mani_viste": False})
    if mani is not None:
        for lato, (confermato, disaccordo, viste) in confronto_mani(posa, mani, larghezza, altezza, scala).items():
            risultato[lato]["mani_confermano"] = confermato
            risultato[lato]["mani_disaccordo"] = disaccordo
            risultato[lato]["mani_viste"] = viste
    for tabella in risultato.values():
        tabella["anomalo"] = tabella["scatto"] | tabella["mani_disaccordo"]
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

def dentro_tratto(t, inizio, fine, margine):
    if fine - inizio > 3 * margine:  # si tolgono i passaggi tra un tratto e l'altro
        inizio, fine = inizio + margine, fine - margine
    return (t >= inizio) & (t < fine), fine - inizio


def riassunto(posa, errori, coord, scala_px, scala_metri, tratti, margine):
    righe = []
    t = posa["t_s"].to_numpy()
    for nome_tratto, inizio, fine in tratti:
        dentro, durata = dentro_tratto(t, inizio, fine, margine)
        fermo = tremolio(coord, dentro, scala_px, scala_metri) if nome_tratto.lower().startswith("ferm") else {}
        for nome, tab in errori.items():
            parte = tab[dentro]
            lunghezze = raffiche(parte["anomalo"].to_numpy())
            riga = {"tratto": nome_tratto, "punto": PUNTI[nome], "durata_s": round(durata, 1),
                    "fotogrammi": int(dentro.sum()),
                    "poco_visibile_%": round(100 * parte["poco_visibile"].mean(), 1),
                    "scatti_%": round(100 * parte["scatto"].mean(), 2),
                    "anomali_%": round(100 * parte["anomalo"].mean(), 2),
                    "raffiche_al_minuto": round(len(lunghezze) / (durata / 60), 2) if durata > 0 else None,
                    "raffica_piu_lunga": max(lunghezze) if lunghezze else 0}
            for minimo, massimo, etichetta in CLASSI_RAFFICA:
                riga[f"raffiche_{etichetta}"] = sum(minimo <= l <= massimo for l in lunghezze)
            viste = parte["mani_viste"].to_numpy()
            if viste.any():
                riga["mani_viste_%"] = round(100 * viste.mean(), 1)
                riga["errori_posizione_%"] = round(100 * parte["mani_disaccordo"].to_numpy()[viste].mean(), 1)
            if nome in fermo:
                riga["tremolio_px"] = round(fermo[nome][0], 2)
                if fermo[nome][1] is not None:
                    riga["tremolio_cm"] = round(fermo[nome][1], 2)
            righe.append(riga)
    return pd.DataFrame(righe)


def verifica_con_mani(posa, errori, tratti, margine):
    """Quanto i controlli senza riferimento trovano gli errori di posizione indicati dalle mani."""
    t = posa["t_s"].to_numpy()
    dentro = np.zeros(len(t), bool)
    for _, inizio, fine in tratti:
        dentro |= dentro_tratto(t, inizio, fine, margine)[0]
    tabella = pd.concat([errori[lato][dentro] for lato in POLSI])
    giusti, sbagliati = tabella["mani_confermano"], tabella["mani_disaccordo"]
    if not sbagliati.any():
        return None
    righe = []
    for nome, segnale in (("scatti", tabella["scatto"]), ("visibilità < 0,5", tabella["poco_visibile"])):
        veri, falsi = int((segnale & sbagliati).sum()), int((segnale & giusti).sum())
        righe.append({"controllo": nome,
                      "precisione": round(veri / (veri + falsi), 2) if veri + falsi else None,
                      "errori_trovati": f"{veri}/{int(sbagliati.sum())}",
                      "falsi_allarmi_%": round(100 * falsi / giusti.sum(), 2) if giusti.sum() else None})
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
        anomalo = tab["anomalo"].to_numpy()
        for k, (etichetta, colore) in enumerate((("x", "#555555"), ("y", "#9a9a9a"))):
            asse.plot(t, xy[:, k], color=colore, linewidth=0.9, label=etichetta)
            asse.scatter(t[anomalo], xy[anomalo, k], color="#d62728", s=10, zorder=3)
        asse.fill_between(t, 0, 1, where=tab["poco_visibile"].to_numpy(), transform=asse.get_xaxis_transform(),
                          color="#f2c14e", alpha=0.25, linewidth=0)
        for _, inizio, _ in tratti:
            asse.axvline(inizio, color="#1f77b4", linewidth=0.8, alpha=0.6)
        asse.set_ylabel(PUNTI[nome] + "\n(larghezze spalle)", fontsize=9)
        asse.legend(loc="upper right", fontsize=8)
    for nome_tratto, inizio, _ in tratti:
        assi[0].text(inizio, 1.02, nome_tratto, transform=assi[0].get_xaxis_transform(), fontsize=8, color="#1f77b4")
    assi[-1].set_xlabel("tempo (s)")
    fig.suptitle(titolo + "\nrosso = fotogramma anomalo (scatto o errore di posizione), "
                 "giallo = MediaPipe lo dichiara poco visibile", fontsize=11)
    fig.tight_layout()
    fig.savefig(uscita, dpi=110)
    plt.close(fig)


def video_scheletro(video, posa, errori, tratti, uscita, mani=None):
    import cv2
    filmato = cv2.VideoCapture(str(video))
    if not filmato.isOpened():
        print(f"Non riesco ad aprire {video}: salto il video con lo scheletro.")
        return
    fps = filmato.get(cv2.CAP_PROP_FPS) or 30
    larghezza, altezza = int(filmato.get(cv2.CAP_PROP_FRAME_WIDTH)), int(filmato.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scrittore = cv2.VideoWriter(str(uscita), cv2.VideoWriter_fourcc(*"mp4v"), fps, (larghezza, altezza))
    righe = {int(f): i for i, f in enumerate(posa["frame"])}
    polsi_mani = {}
    if mani is not None:
        polsi_mani = {int(f): g[["p0_x", "p0_y"]].to_numpy() for f, g in mani.groupby("frame")}
    frame = 0
    while True:
        ok, immagine = filmato.read()
        if not ok:
            break
        i = righe.get(frame)
        if i is not None:
            pixel = {n: (int(posa[f"{n}_x"].iat[i] * larghezza), int(posa[f"{n}_y"].iat[i] * altezza)) for n in PUNTI}
            for a, b in CONNESSIONI:
                cv2.line(immagine, pixel[a], pixel[b], (230, 230, 230), 2)
            for n, (x, y) in pixel.items():
                if errori[n]["anomalo"].iat[i]:
                    colore = (40, 40, 220)       # rosso (OpenCV usa BGR)
                elif errori[n]["poco_visibile"].iat[i]:
                    colore = (60, 200, 240)      # giallo
                else:
                    colore = (80, 200, 80)       # verde
                cv2.circle(immagine, (x, y), 6, colore, -1)
            for px, py in polsi_mani.get(frame, []):
                cv2.circle(immagine, (int(px * larghezza), int(py * altezza)), 9, (240, 200, 60), 2)  # azzurro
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
                        help="Nomi dei tratti separati dagli SPAZIO, es. ferma lenti veloci complessi")
    parser.add_argument("--video", action="store_true", help="Crea anche il video con lo scheletro disegnato")
    parser.add_argument("--margine", type=float, default=MARGINE_TRATTO,
                        help="Secondi esclusi all'inizio e alla fine di ogni tratto (default 2)")
    args = parser.parse_args()

    base = base_sessione(args.sessione)
    dati = leggi(base)
    posa, info, mani = dati["posa"], dati["info"], dati["mani"]
    larghezza, altezza = info.get("risoluzione", [640, 480])
    tratti = segmenti(posa, dati["eventi"], args.segmenti)
    errori, coord, scala_px = anomalie(posa, larghezza, altezza, mani)
    scala_metri = None
    if dati["posa3d"] is not None:
        p3 = dati["posa3d"]
        sx = p3[["left_shoulder_x", "left_shoulder_y", "left_shoulder_z"]].to_numpy()
        dx = p3[["right_shoulder_x", "right_shoulder_y", "right_shoulder_z"]].to_numpy()
        scala_metri = float(np.median(np.linalg.norm(sx - dx, axis=1)))

    tabella = riassunto(posa, errori, coord, scala_px, scala_metri, tratti, args.margine)
    tabella.to_csv(str(base) + "_stabilita.csv", index=False)
    grafico(errori, coord, tratti, str(base) + "_stabilita.png", Path(base).name)

    durata = posa["t_s"].iloc[-1] - posa["t_s"].iloc[0]
    fps = (len(posa) - 1) / durata if durata > 0 else 0
    print(f"\n{Path(base).name}: {len(posa)} fotogrammi con la persona"
          + (f" su {info['frame_totali']}" if info.get("frame_totali") else "")
          + f", {fps:.1f} fotogrammi al secondo; spalle larghe circa {scala_px:.0f} px"
          + (f" ({scala_metri * 100:.0f} cm)" if scala_metri else ""))
    if fps < FPS_MINIMI:
        print(f"ATTENZIONE: meno di {FPS_MINIMI} fotogrammi al secondo. Di solito succede con poca luce: la webcam "
              "allunga l'esposizione, i movimenti diventano mossi e i punti sbagliano di più. Registra con più luce.")
    if mani is None:
        print("Manca *_mani.csv: gli errori di posizione dei polsi non sono stati cercati "
              "(crealo con: python src/estrai_da_video.py <video>).")
    pd.set_option("display.width", 220)
    colonne = ["tratto", "punto", "poco_visibile_%", "scatti_%", "anomali_%", "raffica_piu_lunga",
               "raffiche_1", "raffiche_2-4", "raffiche_5-9", "raffiche_10+"]
    colonne += [c for c in ("mani_viste_%", "errori_posizione_%", "tremolio_px", "tremolio_cm") if c in tabella.columns]
    print(tabella[colonne].to_string(index=False))

    if mani is not None:
        verifica = verifica_con_mani(posa, errori, tratti, args.margine)
        if verifica is not None:
            print("\nPolsi: quanto i controlli senza riferimento trovano gli errori di posizione indicati dalle mani")
            print(verifica.to_string(index=False))
    print(f"\nRisultati: {base}_stabilita.csv e {base}_stabilita.png")

    if args.video:
        video = Path(str(base) + ".mp4")
        if video.exists():
            print("Creo il video con lo scheletro...")
            video_scheletro(video, posa, errori, tratti, str(base) + "_scheletro.mp4", mani)
            print(f"Video: {base}_scheletro.mp4")
        else:
            print(f"Non trovo {video.name}: registra con --video per avere il video con lo scheletro.")


if __name__ == "__main__":
    main()
