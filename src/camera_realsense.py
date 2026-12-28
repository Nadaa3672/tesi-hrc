"""Lettura della camera Intel RealSense (D435if): colore + profondità.

La RealSense dà due immagini per ogni istante:
  - il COLORE, come una webcam normale;
  - la PROFONDITÀ: per ogni pixel, quanto dista quel punto dalla camera (in millimetri).
Qui la profondità viene "allineata" al colore: lo stesso pixel (x, y) nelle due
immagini corrisponde allo stesso punto della scena. Così, se MediaPipe trova il
polso nel pixel (x, y) dell'immagine a colori, la sua distanza vera si legge nello
stesso pixel della profondità, e da lì si calcola la sua posizione in metri.

Sistema di riferimento dei punti in metri (quello della camera):
  x verso destra dell'immagine, y verso il basso, z in avanti (distanza dalla camera).

Note pratiche:
  - va collegata a una porta USB 3: su USB 2 spesso non funziona o va a scatti;
  - la profondità è affidabile da circa 30 cm a 3 m dalla camera;
  - serve la libreria:  pip install pyrealsense2
"""

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # la libreria serve solo se si usa la RealSense
    rs = None

MEZZA_FINESTRA = 2  # pixel: la profondità di un punto è la mediana in un quadrato 5x5


class CameraRealSense:
    def __init__(self, larghezza=640, altezza=480, fps=30, fps_costanti=False):
        if rs is None:
            raise SystemExit("Manca la libreria della RealSense. Installa con:  pip install pyrealsense2")
        contesto = rs.context()
        if len(contesto.query_devices()) == 0:
            raise SystemExit("Nessuna RealSense collegata. Controlla il cavo e che la porta sia USB 3.")
        self.larghezza, self.altezza, self.fps = larghezza, altezza, fps
        self.pipeline = rs.pipeline()
        configurazione = rs.config()
        configurazione.enable_stream(rs.stream.color, larghezza, altezza, rs.format.bgr8, fps)
        configurazione.enable_stream(rs.stream.depth, larghezza, altezza, rs.format.z16, fps)
        profilo = self.pipeline.start(configurazione)

        dispositivo = profilo.get_device()
        self.scala_profondita = dispositivo.first_depth_sensor().get_depth_scale()  # metri per unità
        self.allineatore = rs.align(rs.stream.color)

        # Con poca luce la camera a colori, per esporre di più, può ridurre i fotogrammi al
        # secondo ("auto exposure priority"). Con fps_costanti si disattiva questa priorità:
        # i fotogrammi restano 30 al secondo, a costo di immagini più scure.
        self.priorita_esposizione_disattivata = False
        if fps_costanti:
            for sensore in dispositivo.query_sensors():
                if (sensore.supports(rs.option.auto_exposure_priority)
                        and sensore.get_info(rs.camera_info.name) == "RGB Camera"):
                    sensore.set_option(rs.option.auto_exposure_priority, 0)
                    self.priorita_esposizione_disattivata = True
        flusso_colore = profilo.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrinseci = flusso_colore.get_intrinsics()

        def info(campo):
            try:
                return dispositivo.get_info(campo)
            except RuntimeError:
                return ""

        self.descrizione = {
            "camera": info(rs.camera_info.name),
            "seriale": info(rs.camera_info.serial_number),
            "firmware": info(rs.camera_info.firmware_version),
            "usb": info(rs.camera_info.usb_type_descriptor),
            "scala_profondita_m": self.scala_profondita,
            "priorita_esposizione_disattivata": self.priorita_esposizione_disattivata,
            "intrinseci_colore": {
                "larghezza": self.intrinseci.width, "altezza": self.intrinseci.height,
                "fx": self.intrinseci.fx, "fy": self.intrinseci.fy,
                "cx": self.intrinseci.ppx, "cy": self.intrinseci.ppy,
                "modello_distorsione": str(self.intrinseci.model),
                "coefficienti_distorsione": [float(c) for c in self.intrinseci.coeffs],
            },
        }

    def leggi(self):
        """(ok, immagine a colori BGR, profondità allineata in unità grezze uint16, n. fotogramma camera)."""
        try:
            fotogrammi = self.allineatore.process(self.pipeline.wait_for_frames(5000))
        except RuntimeError:
            return False, None, None, None
        colore, profondita = fotogrammi.get_color_frame(), fotogrammi.get_depth_frame()
        if not colore or not profondita:
            return False, None, None, None
        return (True, np.asanyarray(colore.get_data()).copy(),
                np.asanyarray(profondita.get_data()).copy(), colore.get_frame_number())

    def deproietta(self, px, py, distanza):
        """Pixel dell'immagine a colori + distanza in metri -> (x, y, z) in metri nel
        sistema della camera, tenendo conto delle caratteristiche dell'obiettivo."""
        return tuple(rs.rs2_deproject_pixel_to_point(self.intrinseci, [float(px), float(py)], distanza))

    def chiudi(self):
        self.pipeline.stop()


def distanza_punto(profondita, px, py, scala, mezza=MEZZA_FINESTRA):
    """Distanza in metri nel pixel (px, py): mediana dei valori validi in un piccolo
    quadrato intorno, così un pixel sul bordo di un oggetto non dà un valore sbagliato.
    None se il punto è fuori dall'immagine o non c'è profondità valida."""
    altezza, larghezza = profondita.shape
    x, y = int(round(px)), int(round(py))
    if not (0 <= x < larghezza and 0 <= y < altezza):
        return None
    finestra = profondita[max(0, y - mezza):y + mezza + 1, max(0, x - mezza):x + mezza + 1]
    validi = finestra[finestra > 0]
    if validi.size == 0:
        return None
    return float(np.median(validi)) * scala


def punto_3d(px, py, distanza, fx, fy, cx, cy):
    """Versione semplice di deproietta (senza distorsione dell'obiettivo), per
    rielaborare i dati salvati senza la camera collegata, usando gli intrinseci
    scritti in *_info.json.
    Verificata il 12/12 sulla registrazione pilota (2645 punti): stessi valori di deproietta,
    tranne 4 punti (al massimo 5 mm) dove l'arrotondamento delle coordinate nel CSV sposta
    di un pixel la finestra in cui si legge la profondità."""
    return (px - cx) / fx * distanza, (py - cy) / fy * distanza, distanza
