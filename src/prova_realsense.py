"""Prova veloce della camera Intel RealSense, prima di registrare.

Controlla che la camera sia collegata bene (porta USB 3), misura quanti fotogrammi
al secondo arrivano davvero e salva una foto: a sinistra il colore, a destra la
profondità (colori caldi = vicino, freddi = lontano, nero = profondità mancante).
Nella finestra, al centro dell'immagine, scrive la distanza misurata: avvicina
la mano per vedere se cambia.

Uso:
    python src/prova_realsense.py
    python src/prova_realsense.py --fps-costanti
    python src/prova_realsense.py --risoluzione 1280x720
I fotogrammi al secondo sono misurati dopo i primi 2 secondi, quando la camera
ha finito di regolarsi; "persi dalla camera" sono i fotogrammi che la camera ha
saltato (per luce o collegamento), contati dal suo numero di fotogramma.
Premi Q per chiudere prima dei 10 secondi.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from camera_realsense import CameraRealSense, distanza_punto

CARTELLA_DATI = Path(__file__).resolve().parents[1] / "data"


def main():
    parser = argparse.ArgumentParser(description="Prova della camera RealSense.")
    parser.add_argument("--risoluzione", default="640x480")
    parser.add_argument("--secondi", type=float, default=10)
    parser.add_argument("--fps-costanti", action="store_true",
                        help="Disattiva la priorità all'esposizione della camera a colori")
    args = parser.parse_args()
    larghezza, altezza = (int(v) for v in args.risoluzione.lower().split("x"))

    camera = CameraRealSense(larghezza, altezza, 30, fps_costanti=args.fps_costanti)
    if args.fps_costanti:
        print("Priorità all'esposizione disattivata:", camera.priorita_esposizione_disattivata)
    d = camera.descrizione
    print(f"Camera: {d['camera']}  seriale {d['seriale']}  firmware {d['firmware']}")
    print(f"Collegata a USB {d['usb']}")
    if d["usb"] and not d["usb"].startswith("3"):
        print("ATTENZIONE: non è una porta USB 3. Cambia porta, altrimenti la camera va a scatti.")

    inizio, n, ultima = time.perf_counter(), 0, None
    dopo_2s, primo_numero, ultimo_numero, t_primo, t_ultimo = 0, None, None, None, None
    try:
        while time.perf_counter() - inizio < args.secondi:
            ok, colore, profondita, numero = camera.leggi()
            if not ok:
                print("Nessun fotogramma dalla camera: controlla il cavo e la porta.")
                break
            n += 1
            adesso = time.perf_counter()
            if adesso - inizio >= 2:
                if primo_numero is None:
                    primo_numero, t_primo = numero, adesso
                else:
                    dopo_2s += 1
                ultimo_numero, t_ultimo = numero, adesso
            distanza = distanza_punto(profondita, larghezza / 2, altezza / 2, camera.scala_profondita)
            testo = f"centro: {distanza:.2f} m" if distanza else "centro: profondità mancante"
            mostra = colore.copy()
            cv2.drawMarker(mostra, (larghezza // 2, altezza // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(mostra, testo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Prova RealSense (Q = chiudi)", mostra)
            ultima = (colore, profondita)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        camera.chiudi()
        cv2.destroyAllWindows()

    durata = time.perf_counter() - inizio
    print(f"{n} fotogrammi in {durata:.1f} s (compresa la partenza)")
    if t_primo is not None and t_ultimo > t_primo:
        print(f"Dopo i primi 2 secondi: {dopo_2s / (t_ultimo - t_primo):.1f} fotogrammi al secondo")
        attesi = ultimo_numero - primo_numero
        print(f"Fotogrammi persi dalla camera: {max(0, attesi - dopo_2s)} su {attesi}")
    if ultima is not None:
        colore, profondita = ultima
        valida = profondita > 0
        print(f"Pixel con profondità valida nell'ultima immagine: {100 * valida.mean():.0f}%")
        metri = profondita * camera.scala_profondita
        vista = np.zeros_like(colore)
        if valida.any():
            vicino, lontano = np.percentile(metri[valida], [2, 98])
            scala = np.clip((metri - vicino) / max(lontano - vicino, 1e-6) * 255, 0, 255).astype(np.uint8)
            vista = cv2.applyColorMap(255 - scala, cv2.COLORMAP_JET)
            vista[~valida] = 0
        CARTELLA_DATI.mkdir(exist_ok=True)
        uscita = CARTELLA_DATI / f"prova_realsense_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(uscita), np.hstack([colore, vista]))
        print(f"Foto salvata: {uscita}")


if __name__ == "__main__":
    main()
