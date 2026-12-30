"""Divide una sessione del task con i blocchetti nelle sue 15 prove.

Ogni prova comincia e finisce con un battito di mani. I battiti si trovano così:
  1. nell'audio: suoni brevi e forti (sopra SOGLIA_DB in finestre da 10 ms);
  2. suono "da battito": un blocchetto sul legno ha più energia sotto 1000 Hz
     (quota_basse) di un battito di mani, salvo i suoni con mani vicinissime, lunghi
     e forti, che sono sempre battiti (BATTITO_SICURO, aggiunto il 30/12);
  3. nel video: in quel momento i due polsi sono abbastanza vicini;
  4. due battiti veri non sono mai a meno di VICINI_S secondi: se capita, si tiene
     il più forte.
Le soglie vengono dal controllo a occhio di tutti i suoni forti di normale1, sera1,
normale2 e distrazione1 (12–14/12): 120 battiti, 7 colpi di blocchetti. I battiti hanno
quota_basse fino a 0,31 e polsi fino a 1,37 larghezze di spalle (distrazione1, 227,8 s:
per questo la soglia dei polsi è passata da 1,3 a 1,6); i colpi di blocchetti hanno
quota_basse da 0,33 in su, oppure polsi a 1,94, oppure sono stati tolti dalla regola
dei 5 secondi. Un battito troppo leggero (normale2, 370,35 s) va incluso a mano. I margini sono stretti: l'immagine di controllo va SEMPRE
guardata, e un errore si corregge con --escludi / --includi.

I battiti confermati vanno a coppie: inizio e fine di ogni prova. A ogni prova
si associano configurazione, ordine del post-it ed errore voluto, dal piano del
protocollo (PIANO qui sotto).

Crea, accanto ai file della sessione:
  *_prove.csv              una riga per prova: tempi di inizio e fine (stesso orologio
                           di posa e video), durata, configurazione, errore voluto
  *_battiti.csv            tutti i suoni forti trovati, con la distanza tra i polsi e
                           se sono stati presi come battiti
  *_battiti_controllo.jpg  un fotogramma per ogni suono forte (verde = battito,
                           rosso = scartato), per controllare a occhio

Serve *_pose.csv: con --posa-dopo prima esegui estrai_da_video.py.

Uso:
    python src/dividi_prove.py C:\\datiTesi\\registrazioni\\20261212_165706_normale1
    (dopo il controllo a occhio, se serve:  ... --escludi 137.2 --includi 213.6)
"""

import argparse
import json
import re
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SOGLIA_DB = -20.0      # dBFS in finestre da 10 ms: battiti e colpi forti
QUOTA_BASSE_MAX = 0.32 # quota di energia sotto 1000 Hz: sopra è un colpo di blocchetto...
# ...a meno che il suono abbia tutto di un battito: mani vicinissime, suono lungo e forte.
# Aggiunto il 30/12: in normale3 i battiti avevano più energia sotto 1000 Hz (quota mediana
# 0,21 invece di 0,08–0,14 a dicembre; 9 battiti tra 0,32 e 0,47). I colpi di blocchetti visti
# in tutte le sessioni sono brevi e deboli (10–30 ms, sotto −15 dB) oppure con le mani lontane
# (0,97 e 1,94 larghezze di spalle), quindi non rientrano in questa eccezione.
BATTITO_SICURO = {"polsi_max": 0.6, "durata_min_ms": 30, "picco_min_db": -13.0}
DISTANZA_MAX = 1.6     # larghezze di spalle tra i due polsi (battito vero più lontano visto: 1,37)
VICINI_S = 5.0         # due battiti veri distano sempre di più (prova più breve vista: 8,9 s)
FINESTRA_S = 0.3       # si cerca la distanza minima tra i polsi entro ±0,3 s dal suono
UNISCI_S = 0.3         # suoni più vicini di così sono lo stesso evento
N_PROVE = 15

CONFIGURAZIONI = ["C1", "C2", "C3"]               # si ripetono in quest'ordine
ORDINI_C2 = {2: "O1", 5: "O2", 8: "O3", 11: "O1", 14: "O2"}
ORDINI = {"O1": "4,1,6,2,5,3", "O2": "2,5,3,6,1,4", "O3": "6,3,1,5,4,2"}
# prove con l'errore voluto EFFETTIVAMENTE fatto, per sessione (piano del protocollo,
# corretto quando un errore previsto non è stato fatto)
PIANO = {
    "pilota": [5],
    "normale1": [4, 8, 12],
    "sera1": [3, 7, 11],
    "normale2": [5, 9, 13],
    "distrazione1": [2, 6, 10],
    "sera2": [8, 12],          # prova 4: errore previsto ma dimenticato (detto da Nada, 14/12)
    "distrazione2": [3, 7, 11],
    # sessioni con tre livelli di distrazione (dal 29/12): normale = livello 0,
    # distrazione = livello 1 (parole con una lettera), doppia = livello 2 (parole
    # alternando due lettere). Un errore per configurazione, in prove diverse.
    "normale3": [4, 11, 15],
    "doppia1": [5, 7, 12],
    "distrazione3": [6, 8, 13],
    "distrazione4": [3, 10, 14],
    "normale4": [5, 9, 13],
    "doppia2": [4, 9, 11],
}
ERRORI = {"C1": "due blocchetti scambiati", "C2": "due blocchetti scambiati",
          "C3": "blocchetto in cima storto"}


def suoni_forti(base, soglia_db=SOGLIA_DB):
    """Suoni sopra soglia_db, con il tempo sullo stesso orologio del video."""
    with wave.open(base + ".wav") as w:
        frequenza = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    passo = frequenza // 100  # 10 ms
    n = len(x) // passo
    db = 20 * np.log10(np.sqrt((x[:n * passo].reshape(n, passo) ** 2).mean(1)) + 1e-9)

    # dal numero del campione al tempo: *_audio_tempi.csv dà il tempo del primo campione di ogni blocco
    blocchi = pd.read_csv(base + "_audio_tempi.csv")
    campioni = np.arange(n) * passo
    i = np.searchsorted(blocchi["campione_iniziale"].values, campioni, side="right") - 1
    tempi = blocchi["t_s"].values[i] + (campioni - blocchi["campione_iniziale"].values[i]) / frequenza

    sopra = np.where(db > soglia_db)[0]
    eventi = []
    for j in sopra:
        if eventi and tempi[j] - tempi[eventi[-1][-1]] <= UNISCI_S:
            eventi[-1].append(j)
        else:
            eventi.append([j])
    return pd.DataFrame({"t_s": [round(float(tempi[e[0]]), 3) for e in eventi],
                         "durata_ms": [10 * len(e) for e in eventi],
                         "picco_db": [round(float(db[e].max()), 1) for e in eventi],
                         "quota_basse": [quota_basse(x, e[0] * passo, frequenza) for e in eventi]})


def quota_basse(x, inizio, frequenza):
    """Quota dell'energia sotto 1000 Hz nei 30 ms dopo il picco del suono."""
    finestra = x[max(0, inizio - frequenza // 100):inizio + frequenza * 6 // 100]
    picco = max(0, inizio - frequenza // 100) + int(np.argmax(np.abs(finestra)))
    pezzo = x[max(0, picco - frequenza // 200):picco + frequenza * 3 // 100]
    if len(pezzo) < 32:
        return np.nan
    spettro = np.abs(np.fft.rfft(pezzo * np.hanning(len(pezzo)))) ** 2
    frequenze = np.fft.rfftfreq(len(pezzo), 1 / frequenza)
    return round(float(spettro[frequenze < 1000].sum() / max(spettro.sum(), 1e-20)), 2)


def distanza_polsi(base):
    """Distanza tra i due polsi nell'immagine, in larghezze di spalle, per ogni fotogramma."""
    posa = pd.read_csv(base + "_pose.csv")
    larghezza, altezza = 640, 480
    info = Path(base + "_info.json")
    if info.exists():
        larghezza, altezza = json.loads(info.read_text(encoding="utf-8"))["risoluzione"]
    rapporto = altezza / larghezza  # x e y sono in frazioni di larghezza e altezza: si riportano alla stessa scala
    spalle = np.hypot(posa.left_shoulder_x - posa.right_shoulder_x,
                      (posa.left_shoulder_y - posa.right_shoulder_y) * rapporto).median()
    polsi = np.hypot(posa.left_wrist_x - posa.right_wrist_x,
                     (posa.left_wrist_y - posa.right_wrist_y) * rapporto) / spalle
    return posa["t_s"].values, polsi.values


def immagine_controllo(base, suoni):
    tempi_video = pd.read_csv(base + "_tempi.csv")["t_s"].values if Path(base + "_tempi.csv").exists() else None
    video = cv2.VideoCapture(base + ".mp4")
    if tempi_video is None or not video.isOpened():
        return False
    riquadri = []
    for k, s in suoni.iterrows():
        video.set(cv2.CAP_PROP_POS_FRAMES, int(np.searchsorted(tempi_video, s.t_s)))
        ok, img = video.read()
        if not ok:
            continue
        img = cv2.resize(img, (256, 192))
        colore = (0, 200, 0) if s.battito else (0, 0, 255)
        cv2.rectangle(img, (0, 0), (255, 191), colore, 4)
        cv2.putText(img, f"{k + 1}: {s.t_s:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(img, s.ruolo, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        riquadri.append(img)
    if not riquadri:
        return False
    while len(riquadri) % 6:
        riquadri.append(np.zeros_like(riquadri[0]))
    righe = [np.hstack(riquadri[i:i + 6]) for i in range(0, len(riquadri), 6)]
    cv2.imwrite(base + "_battiti_controllo.jpg", np.vstack(righe), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def scegli_battiti(suoni, escludi, includi):
    """Colonna 'battito' (vero/falso) e 'motivo' per ogni suono forte."""
    motivi = []
    for _, s in suoni.iterrows():
        if any(abs(s.t_s - t) <= 0.5 for t in includi):
            motivi.append("incluso a mano")
        elif any(abs(s.t_s - t) <= 0.3 for t in escludi):
            motivi.append("escluso a mano")
        elif not s.quota_basse < QUOTA_BASSE_MAX and not (
                s.distanza_polsi < BATTITO_SICURO["polsi_max"]
                and s.durata_ms >= BATTITO_SICURO["durata_min_ms"]
                and s.picco_db >= BATTITO_SICURO["picco_min_db"]):
            motivi.append("suono da blocchetto")
        elif not s.distanza_polsi < DISTANZA_MAX:
            motivi.append("mani lontane")
        else:
            motivi.append("")
    suoni["motivo"] = motivi
    suoni["battito"] = [m in ("", "incluso a mano") for m in motivi]
    # due battiti troppo vicini: si tiene il più forte (non vale per quelli scelti a mano)
    cambiato = True
    while cambiato:
        cambiato = False
        indici = list(suoni.index[suoni.battito])
        for a, b in zip(indici, indici[1:]):
            if suoni.t_s[b] - suoni.t_s[a] < VICINI_S:
                debole = a if suoni.picco_db[a] < suoni.picco_db[b] else b
                if suoni.motivo[debole] == "incluso a mano":
                    debole = b if debole == a else a
                if suoni.motivo[debole] == "incluso a mano":
                    continue
                suoni.loc[debole, ["battito", "motivo"]] = [False, "troppo vicino a un altro"]
                cambiato = True
                break
    return suoni


def elabora(base, escludi=(), includi=()):
    base = str(Path(base)).removesuffix(".mp4")
    nome = Path(base).name
    sessione = nome.split("_", 2)[2] if nome.count("_") >= 2 else nome
    condizione = re.sub(r"\d+$", "", sessione)
    if sessione not in PIANO:
        print(f"ATTENZIONE: '{sessione}' non è nel piano: nessun errore voluto associato.")
    errori_voluti = PIANO.get(sessione, [])

    suoni = suoni_forti(base)
    # un battito indicato a mano ma più debole della soglia (per esempio battito leggero):
    # si cerca il suono più forte entro ±0,5 s, anche sotto la soglia
    mancanti = [t for t in includi if not any(abs(suoni.t_s - t) <= 0.3)]
    if mancanti:
        deboli = suoni_forti(base, soglia_db=-40.0)
        for t in mancanti:
            vicini = deboli[(deboli.t_s - t).abs() <= 0.5]
            if len(vicini):
                suoni = pd.concat([suoni, vicini.loc[[vicini.picco_db.idxmax()]]])
            else:
                print(f"ATTENZIONE: nessun suono vicino a {t} s da includere.")
        suoni = suoni.sort_values("t_s").reset_index(drop=True)
    t_posa, polsi = distanza_polsi(base)
    distanze = []
    for t in suoni.t_s:
        vicino = (t_posa > t - FINESTRA_S) & (t_posa < t + FINESTRA_S)
        distanze.append(round(float(np.nanmin(polsi[vicino])), 2) if vicino.any() else np.nan)
    suoni["distanza_polsi"] = distanze
    suoni = scegli_battiti(suoni, escludi, includi)
    battiti = suoni[suoni.battito].reset_index(drop=True)

    suoni["ruolo"] = ""
    righe = []
    for k in range(len(battiti) // 2):
        numero = k + 1
        inizio, fine = battiti.t_s[2 * k], battiti.t_s[2 * k + 1]
        configurazione = CONFIGURAZIONI[(numero - 1) % 3]
        ordine = ORDINI_C2.get(numero, "") if configurazione == "C2" else ""
        errore = numero in errori_voluti
        righe.append({
            "sessione": sessione, "condizione": condizione, "prova": numero,
            "configurazione": configurazione, "ordine": ordine,
            "sequenza": ORDINI.get(ordine, ""),
            "errore_voluto": errore, "tipo_errore": ERRORI[configurazione] if errore else "",
            "t_inizio": inizio, "t_fine": fine, "durata_s": round(fine - inizio, 2),
        })
        suoni.loc[suoni.t_s == inizio, "ruolo"] = f"inizio {numero}"
        suoni.loc[suoni.t_s == fine, "ruolo"] = f"fine {numero}"
    suoni.loc[~suoni.battito, "ruolo"] = "scartato: " + suoni.loc[~suoni.battito, "motivo"]
    prove = pd.DataFrame(righe)

    prove.to_csv(base + "_prove.csv", index=False)
    suoni.to_csv(base + "_battiti.csv", index=False)
    controllo = immagine_controllo(base, suoni)

    print(f"{nome}: {len(suoni)} suoni forti, {len(battiti)} battiti, {len(prove)} prove.")
    if len(battiti) != 2 * N_PROVE:
        print(f"ATTENZIONE: attesi {2 * N_PROVE} battiti, trovati {len(battiti)}. "
              "Le prove potrebbero essere sfasate: controlla l'immagine dei battiti.")
    scartati = suoni[~suoni.battito]
    for _, s in scartati.iterrows():
        print(f"Scartato {s.t_s:.1f} s: {s.motivo}")
    if len(prove):
        strane = prove[(prove.durata_s < 6) | (prove.durata_s > 60)]
        for _, r in strane.iterrows():
            print(f"ATTENZIONE: la prova {r.prova} dura {r.durata_s} s: controlla i suoi battiti.")
        pause = np.array(prove.t_inizio[1:]) - np.array(prove.t_fine[:-1])
        for k in np.where(pause < 4)[0]:
            print(f"ATTENZIONE: tra la prova {k + 1} e la {k + 2} solo {pause[k]:.1f} s: controlla i battiti.")
    if controllo:
        print(f"Controllo a occhio: {base}_battiti_controllo.jpg")
    if len(prove):
        print(prove[["prova", "configurazione", "ordine", "errore_voluto", "durata_s"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Divide una sessione nelle prove del task con i blocchetti.")
    parser.add_argument("sessioni", nargs="+", help="Prefisso dei file della sessione (anche con .mp4)")
    parser.add_argument("--escludi", type=float, nargs="*", default=[],
                        help="Tempi (s) di suoni da NON considerare battiti, dopo il controllo a occhio")
    parser.add_argument("--includi", type=float, nargs="*", default=[],
                        help="Tempi (s) di suoni da considerare battiti, dopo il controllo a occhio")
    args = parser.parse_args()
    for base in args.sessioni:
        elabora(base, args.escludi, args.includi)


if __name__ == "__main__":
    main()
