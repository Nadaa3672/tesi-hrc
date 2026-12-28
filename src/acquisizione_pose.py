"""Acquisizione della posa del corpo dalla webcam con MediaPipe.

Per ogni fotogramma trova i 33 punti del corpo (spalle, gomiti, polsi, ...)
e li salva in due file CSV, insieme al tempo trascorso dall'inizio:
  *_pose.csv    posizione nell'immagine (x, y da 0 a 1), profondità relativa z, visibilità
  *_pose3d.csv  posizione nello spazio in METRI ("world landmarks" di MediaPipe),
                con l'origine a metà tra le anche: x verso destra dell'immagine,
                y verso il basso, z verso la webcam negativa (valori più piccoli =
                più vicino alla webcam). È una stima da una sola telecamera:
                utile per angoli e confronti, non per misure millimetriche.
L'ora esatta di inizio (inizio_epoch_s in *_info.json) serve ad allineare
altri dispositivi, per esempio lo smartwatch.
Facoltativamente salva anche il video grezzo, per rielaborarlo in futuro
(per esempio per estrarre il viso), e l'audio del microfono.

Con la camera Intel RealSense (--realsense) salva in più:
  *_pose3d_camera.csv  i 33 punti in METRI misurati con la profondità della camera
                       (non stimati): x verso destra, y verso il basso, z = distanza
                       dalla camera. Vuoto quando la profondità in quel punto non c'è.
  *_profondita/        (con --profondita) l'immagine di profondità di ogni fotogramma,
                       PNG a 16 bit in millimetri, allineata al colore: serve per dare
                       la terza dimensione anche a mani e viso, estratti dopo dal video.

Ogni registrazione salva anche *_tempi.csv: per OGNI fotogramma del video il suo tempo
(t_s) e, con la RealSense, il numero del fotogramma dato dalla camera (frame_camera).

Con --posa-dopo la posa NON viene cercata durante la registrazione: si salvano solo
video, profondità e audio, così il computer tiene tutti i 30 fotogrammi al secondo della
camera. Posa, punti in metri, mani e viso si estraggono dopo, con calma:
    python src/estrai_da_video.py <video>.mp4
(Il 12/12 la ricerca della posa in diretta, insieme a video, profondità e audio, ha fatto
scendere la registrazione a 15 fotogrammi al secondo: la camera ne dava 30, ma il
programma ne elaborava uno ogni due.)

Uso (dalla cartella del progetto):
    python src/acquisizione_pose.py --sessione mattina
    python src/acquisizione_pose.py --sessione sera --video --audio
    python src/acquisizione_pose.py --sessione prova --realsense --video --profondita
    python src/acquisizione_pose.py --sessione task --realsense --video --profondita --audio --posa-dopo

Durante la registrazione, nella finestra del video:
    SPAZIO = segna un evento (es. inizio barchetta, fine barchetta, fine aeroplano)
    Q      = ferma la registrazione
"""

import argparse
import contextlib
import csv
import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from camera_realsense import CameraRealSense, distanza_punto
from registra_audio import RegistratoreAudio

CARTELLA_PROGETTO = Path(__file__).resolve().parents[1]
MODELLO = CARTELLA_PROGETTO / "models" / "pose_landmarker_full.task"
CARTELLA_DATI = CARTELLA_PROGETTO / "data"

# Nomi dei 33 punti, nell'ordine di MediaPipe (0 = naso, 11 = spalla sinistra, ...)
NOMI_PUNTI = [p.name.lower() for p in vision.PoseLandmark]
CONNESSIONI = vision.PoseLandmarksConnections.POSE_LANDMARKS


def leggi_argomenti():
    parser = argparse.ArgumentParser(description="Registra la posa del corpo dalla webcam.")
    parser.add_argument("--sessione", required=True,
                        help="Nome della sessione, es. 'mattina' o 'sera'")
    parser.add_argument("--camera", type=int, default=0,
                        help="Indice della webcam (0 = quella predefinita)")
    parser.add_argument("--video", action="store_true",
                        help="Salva anche il video grezzo (.mp4)")
    parser.add_argument("--audio", action="store_true",
                        help="Registra anche l'audio del microfono (.wav)")
    parser.add_argument("--microfono", type=int, default=None,
                        help="Indice del microfono (vedi: python -m sounddevice). Di default quello predefinito")
    parser.add_argument("--note", default="",
                        help="Note libere sulla sessione, es. 'dopo 8 ore di studio'")
    parser.add_argument("--dati", default=None,
                        help="Cartella dove salvare i file (di default data/ nel progetto). "
                             "Meglio fuori da OneDrive, es. C:\\datiTesi\\registrazioni")
    parser.add_argument("--realsense", action="store_true",
                        help="Usa la camera Intel RealSense (colore + profondità) invece della webcam")
    parser.add_argument("--risoluzione", default="640x480",
                        help="Solo RealSense: risoluzione di colore e profondità, es. 640x480 o 1280x720")
    parser.add_argument("--profondita", action="store_true",
                        help="Solo RealSense: salva anche l'immagine di profondità di ogni fotogramma")
    parser.add_argument("--posa-dopo", action="store_true",
                        help="Non cerca la posa durante la registrazione (salva solo video, profondità, "
                             "audio): tiene tutti i fotogrammi. La posa si estrae dopo con estrai_da_video.py")
    return parser.parse_args()


def intestazione_csv():
    colonne = ["frame", "t_s"]
    for nome in NOMI_PUNTI:
        colonne += [f"{nome}_x", f"{nome}_y", f"{nome}_z", f"{nome}_vis"]
    return colonne


def intestazione_csv_3d():
    colonne = ["frame", "t_s"]
    for nome in NOMI_PUNTI:
        colonne += [f"{nome}_x", f"{nome}_y", f"{nome}_z"]
    return colonne


def riga_3d(frame, t_s, risultato):
    """I 33 punti in metri, oppure None se MediaPipe non li ha restituiti."""
    if not getattr(risultato, "pose_world_landmarks", None):
        return None
    riga = [frame, round(t_s, 4)]
    for p in risultato.pose_world_landmarks[0]:
        riga += [round(p.x, 4), round(p.y, 4), round(p.z, 4)]
    return riga


def intestazione_csv_camera():
    colonne = ["frame", "t_s", "frame_camera"]
    for nome in NOMI_PUNTI:
        colonne += [f"{nome}_x", f"{nome}_y", f"{nome}_z"]
    return colonne


def riga_camera(frame, t_s, frame_camera, punti, profondita, camera):
    """I 33 punti in metri misurati con la profondità: per ogni punto si legge la
    distanza nel suo pixel e la si trasforma in coordinate. Celle vuote se manca."""
    altezza, larghezza = profondita.shape
    riga = [frame, round(t_s, 4), frame_camera]
    for p in punti:
        px, py = p.x * larghezza, p.y * altezza
        distanza = distanza_punto(profondita, px, py, camera.scala_profondita)
        if distanza is None:
            riga += ["", "", ""]
        else:
            riga += [round(v, 4) for v in camera.deproietta(px, py, distanza)]
    return riga


class SalvaProfondita:
    """Scrive le immagini di profondità su disco in un thread separato, così la
    registrazione non rallenta. Se il disco non sta al passo, salta qualche immagine
    e lo conta (meglio che bloccare la registrazione)."""

    def __init__(self, cartella):
        self.cartella = Path(cartella)
        self.cartella.mkdir(exist_ok=True)
        self.coda = queue.Queue(maxsize=120)
        self.salvate = 0
        self.perse = 0
        self.thread = threading.Thread(target=self._lavora, daemon=True)
        self.thread.start()

    def aggiungi(self, frame, profondita):
        try:
            self.coda.put_nowait((frame, profondita))
        except queue.Full:
            self.perse += 1

    def _lavora(self):
        while True:
            elemento = self.coda.get()
            if elemento is None:
                break
            frame, profondita = elemento
            cv2.imwrite(str(self.cartella / f"{frame:06d}.png"), profondita,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
            self.salvate += 1

    def chiudi(self):
        self.coda.put(None)
        self.thread.join()
        return {"profondita_salvate": self.salvate, "profondita_perse": self.perse}


def disegna_scheletro(immagine, punti):
    """Disegna linee e punti del corpo sull'immagine (in pixel)."""
    altezza, larghezza = immagine.shape[:2]
    pixel = [(int(p.x * larghezza), int(p.y * altezza)) for p in punti]
    for c in CONNESSIONI:
        if punti[c.start].visibility > 0.5 and punti[c.end].visibility > 0.5:
            cv2.line(immagine, pixel[c.start], pixel[c.end], (255, 255, 255), 2)
    for p, (x, y) in zip(punti, pixel):
        if p.visibility > 0.5:
            cv2.circle(immagine, (x, y), 4, (0, 200, 255), -1)


def main():
    args = leggi_argomenti()

    if not MODELLO.exists():
        raise SystemExit("Modello non trovato. Esegui prima:  python scarica_modelli.py")

    cartella_dati = Path(args.dati) if args.dati else CARTELLA_DATI
    cartella_dati.mkdir(parents=True, exist_ok=True)
    timbro = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = cartella_dati / f"{timbro}_{args.sessione}"

    if args.profondita and not args.realsense:
        raise SystemExit("--profondita funziona solo con --realsense")
    if args.posa_dopo and not args.video:
        raise SystemExit("--posa-dopo richiede --video: la posa si estrae dopo proprio dal video")
    realsense = webcam = None
    if args.realsense:
        try:
            larghezza, altezza = (int(v) for v in args.risoluzione.lower().split("x"))
        except ValueError:
            raise SystemExit("--risoluzione va scritta come 640x480")
        # fps costanti: con poca luce la camera non riduce i fotogrammi al secondo (verificato
        # l'11/12: 30,0 fotogrammi al secondo, nessuno perso, immagine ancora chiara)
        realsense = CameraRealSense(larghezza, altezza, 30, fps_costanti=True)
        print(f"RealSense: {realsense.descrizione['camera']}, collegata a USB {realsense.descrizione['usb']}")
        if realsense.descrizione["usb"] and not realsense.descrizione["usb"].startswith("3"):
            print("ATTENZIONE: la camera non è su una porta USB 3: può andare a scatti o fermarsi.")
    else:
        # Su Windows CAP_DSHOW apre la webcam più velocemente
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        webcam = cv2.VideoCapture(args.camera, backend)
        if not webcam.isOpened():
            raise SystemExit(f"Non riesco ad aprire la webcam {args.camera}. Prova con --camera 1")
        larghezza = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))
        altezza = int(webcam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Il video si apre dopo i primi 3 secondi, quando si conosce la velocità vera della webcam
    # (misurata tra il 1° e il 3° secondo: nel primo la webcam si sta ancora regolando):
    # con poca luce molte webcam scendono a circa 15 fotogrammi al secondo, e un video salvato
    # "a 30" scorrerebbe al doppio della velocità.
    registratore = None
    in_attesa = []
    tempi_attesa = []

    def apri_video(fps_misurati):
        writer = cv2.VideoWriter(str(base) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1.0, fps_misurati), (larghezza, altezza))
        for fotogramma in in_attesa:
            writer.write(fotogramma)
        in_attesa.clear()
        return writer

    opzioni = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELLO)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    frame = 0
    frame_con_persona = 0
    ultimo_frame_camera = None
    camera_saltati = 0  # fotogrammi dati dalla camera ma non registrati (il programma era indietro)
    # tempo del primo e dell'ultimo fotogramma: i fotogrammi al secondo si contano da quando la
    # camera manda immagini, senza i secondi di avvio (il 12/12 l'avvio è durato 5,6 s)
    t_primo = t_ultimo = None
    eventi = []  # tempi (in secondi) in cui hai premuto SPAZIO
    ultimo_ms = -1
    # Due orologi letti nello stesso istante: perf_counter per misurare il tempo
    # trascorso (preciso), time.time per l'ora esatta (serve ad allineare lo smartwatch)
    inizio = time.perf_counter()
    inizio_epoch = time.time()

    microfono = None
    if args.audio:
        microfono = RegistratoreAudio(base, inizio, args.microfono)
        microfono.avvia()
    salva_profondita = SalvaProfondita(str(base) + "_profondita") if args.profondita else None
    posa_in_diretta = not args.posa_dopo
    file_camera = (open(str(base) + "_pose3d_camera.csv", "w", newline="")
                   if realsense and posa_in_diretta else None)
    scrittore_camera = None
    if file_camera is not None:
        scrittore_camera = csv.writer(file_camera)
        scrittore_camera.writerow(intestazione_csv_camera())

    with contextlib.ExitStack() as pila:
        file_tempi = pila.enter_context(open(str(base) + "_tempi.csv", "w", newline=""))
        scrittore_tempi = csv.writer(file_tempi)
        scrittore_tempi.writerow(["frame", "t_s", "frame_camera"])
        rilevatore = scrittore = scrittore_3d = None
        if posa_in_diretta:
            rilevatore = pila.enter_context(vision.PoseLandmarker.create_from_options(opzioni))
            scrittore = csv.writer(pila.enter_context(open(str(base) + "_pose.csv", "w", newline="")))
            scrittore.writerow(intestazione_csv())
            scrittore_3d = csv.writer(pila.enter_context(open(str(base) + "_pose3d.csv", "w", newline="")))
            scrittore_3d.writerow(intestazione_csv_3d())
        else:
            print("Posa NON cercata in diretta (--posa-dopo): a schermo non compare lo scheletro. "
                  "Dopo la registrazione esegui:  python src/estrai_da_video.py " + str(base) + ".mp4")

        print("Registrazione avviata. SPAZIO = segna un evento, Q = ferma.")
        while True:
            if realsense is not None:
                ok, immagine, profondita, frame_camera = realsense.leggi()
            else:
                ok, immagine = webcam.read()
            if not ok:
                print("La camera non restituisce immagini: interrompo.")
                break

            t_s = time.perf_counter() - inizio
            # MediaPipe vuole tempi in millisecondi sempre crescenti
            ms = max(int(t_s * 1000), ultimo_ms + 1)
            ultimo_ms = ms
            if t_primo is None:
                t_primo = t_s
            t_ultimo = t_s
            if realsense is not None:
                if ultimo_frame_camera is not None and frame_camera > ultimo_frame_camera + 1:
                    camera_saltati += frame_camera - ultimo_frame_camera - 1
                ultimo_frame_camera = frame_camera
            scrittore_tempi.writerow([frame, round(t_s, 4), frame_camera if realsense is not None else ""])

            if args.video:
                if registratore is not None:
                    registratore.write(immagine)
                else:
                    in_attesa.append(immagine.copy())
                    tempi_attesa.append(t_s)
                    dopo_un_secondo = [x for x in tempi_attesa if x >= 1.0]
                    # serve almeno un secondo di fotogrammi dopo il primo: se la camera all'avvio
                    # si ferma qualche istante, si aspetta invece di dividere per zero
                    if t_s >= 3.0 and len(dopo_un_secondo) >= 2 and t_s - dopo_un_secondo[0] >= 1.0:
                        registratore = apri_video((len(dopo_un_secondo) - 1) / (t_s - dopo_un_secondo[0]))
            if microfono is not None:
                microfono.svuota()
            if salva_profondita is not None:
                salva_profondita.aggiungi(frame, profondita)

            risultato = None
            if posa_in_diretta:
                rgb = cv2.cvtColor(immagine, cv2.COLOR_BGR2RGB)
                risultato = rilevatore.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)

            if risultato is not None and risultato.pose_landmarks:
                punti = risultato.pose_landmarks[0]
                riga = [frame, round(t_s, 4)]
                for p in punti:
                    riga += [round(p.x, 5), round(p.y, 5), round(p.z, 5), round(p.visibility, 3)]
                scrittore.writerow(riga)
                riga3d = riga_3d(frame, t_s, risultato)
                if riga3d is not None:
                    scrittore_3d.writerow(riga3d)
                if scrittore_camera is not None:
                    scrittore_camera.writerow(riga_camera(frame, t_s, frame_camera, punti, profondita, realsense))
                frame_con_persona += 1
                disegna_scheletro(immagine, punti)

            fps = frame / (t_s - t_primo) if t_s > t_primo else 0
            cv2.putText(immagine, f"REC {args.sessione}  {t_s:5.1f}s  {fps:4.1f} fps",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(immagine, f"Eventi: {len(eventi)}   (SPAZIO = evento, Q = stop)",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if microfono is not None and microfono.ultimo_db is not None:
                cv2.putText(immagine, f"Audio: {microfono.ultimo_db:6.1f} dBFS",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("Acquisizione posa", immagine)
            frame += 1

            tasto = cv2.waitKey(1) & 0xFF
            if tasto == ord(" "):
                eventi.append(round(t_s, 3))
                print(f"Evento {len(eventi)} a {t_s:.1f} s")
            elif tasto in (ord("q"), ord("Q")):
                break

    durata = time.perf_counter() - inizio
    fps_medi = (frame - 1) / (t_ultimo - t_primo) if frame > 1 and t_ultimo > t_primo else 0
    info_audio = microfono.ferma() if microfono is not None else {}
    info_profondita = salva_profondita.chiudi() if salva_profondita is not None else {}
    if file_camera is not None:
        file_camera.close()
    if realsense is not None:
        realsense.chiudi()
    else:
        webcam.release()
    if args.video and registratore is None and in_attesa:  # registrazione più corta di 3 secondi
        registratore = apri_video(len(in_attesa) / max(durata, 1e-3))
    if registratore is not None:
        registratore.release()
    cv2.destroyAllWindows()

    with open(str(base) + "_eventi.csv", "w", newline="") as f:
        scrittore = csv.writer(f)
        scrittore.writerow(["evento", "t_s"])
        for numero, t in enumerate(eventi, start=1):
            scrittore.writerow([numero, t])

    # Informazioni sulla sessione, utili quando confronterai più registrazioni
    info = {
        "sessione": args.sessione,
        "note": args.note,
        "inizio": timbro,
        "inizio_epoch_s": round(inizio_epoch, 3),
        "durata_s": round(durata, 1),
        "frame_totali": frame,
        "frame_con_persona": frame_con_persona if posa_in_diretta else None,
        "posa": "in diretta" if posa_in_diretta else "dopo, con estrai_da_video.py",
        "fps_medi": round(fps_medi, 1),
        "avvio_s": round(t_primo, 1) if t_primo is not None else None,
        "risoluzione": [larghezza, altezza],
        "modello": MODELLO.name,
        "mediapipe": mp.__version__,
        "video_salvato": bool(args.video),
        "eventi": len(eventi),
        "audio_salvato": bool(args.audio),
        **info_audio,
        "sorgente": "realsense" if realsense is not None else "webcam",
        **({"realsense": realsense.descrizione,
            "fotogrammi_camera_saltati": camera_saltati} if realsense is not None else {}),
        **info_profondita,
    }
    with open(str(base) + "_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    if posa_in_diretta:
        print(f"Fatto: {frame_con_persona}/{frame} fotogrammi con una persona, {durata:.1f} s "
              f"({fps_medi:.1f} fotogrammi al secondo).")
    else:
        print(f"Fatto: {frame} fotogrammi, {durata:.1f} s ({fps_medi:.1f} fotogrammi al secondo).")
    if realsense is not None:
        quota = camera_saltati / max(1, frame + camera_saltati)
        print(f"Fotogrammi della camera non registrati: {camera_saltati} ({quota:.1%}).")
        if quota > 0.02:
            print("ATTENZIONE: il computer non sta al passo con la camera. Collega il caricabatterie, "
                  "chiudi gli altri programmi" + ("" if args.posa_dopo else " e usa --posa-dopo") + ".")
    elif durata > 0 and fps_medi < 24:
        print("ATTENZIONE: meno di 24 fotogrammi al secondo. Di solito è poca luce: la camera allunga "
              "l'esposizione e i movimenti risultano mossi. Aggiungi luce frontale e riprova.")
    if info_audio.get("audio_picco_dbfs") is not None and info_audio["audio_picco_dbfs"] < -30:
        print(f"ATTENZIONE: l'audio è quasi muto (suono più forte: {info_audio['audio_picco_dbfs']:.0f} dBFS; "
              "con il microfono funzionante un battito di mani di solito supera -20). Controlla il microfono usato: "
              f"{info_audio.get('microfono', '?')}.")
    if info_profondita.get("profondita_perse"):
        print(f"ATTENZIONE: {info_profondita['profondita_perse']} immagini di profondità non salvate "
              "(il disco non stava al passo).")
    print(f"File salvati in {cartella_dati} con prefisso {base.name}")


if __name__ == "__main__":
    main()
