# Tesi HRC – acquisizione e analisi di segnali sulla persona

Framework in Python che, con webcam, microfono e smartwatch, raccoglie segnali su una persona mentre
lavora (corpo e arti con la profondità, mani, viso, orientamento della testa, emozioni, audio, movimento
del polso e battito cardiaco), li sincronizza sullo stesso orologio e li trasforma in misure ("dimensioni")
per sessione e per finestre di tempo. Le misure a finestre sono la base per l'analisi nel tempo
della stessa persona (per esempio riposata e poi affaticata).

Funziona anche su video non registrati con questo progetto, per esempio quelli di un dataset pubblico:
in quel caso la posa del corpo viene estratta direttamente dal video. Contiene anche il lettore del
dataset pubblico di Yasar et al. (2024) sulla fatica del braccio, con le stesse misure dello smartwatch.

## Struttura

```
tesi-hrc/
├── scarica_modelli.py         scarica i modelli di MediaPipe in models/
├── requirements.txt           librerie Python necessarie
├── DIARIO.md                  diario di bordo: decisioni prese e perché
├── src/
│   ├── dividi_prove.py        task con i blocchetti: battiti di mani -> le 15 prove della sessione
│   ├── misure_prove.py        task con i blocchetti: misure per ogni prova (durata, polso, pause, sguardi, orologio)
│   ├── scatola.py             task con i blocchetti: posizione della scatola e mano sopra la scatola (con la profondità)
│   ├── spazio_comune.py       alternativa appresa: una rete causale per segnale -> spazio comune -> stesso valore
│   ├── pipeline.py            pipeline 1.0: tutti i segnali -> tempo che manca alla fine della prova, con studi ablativi
│   ├── acquisizione_pose.py   webcam o RealSense (+ microfono) -> corpo in tempo reale (anche in metri), video, audio, eventi
│   ├── camera_realsense.py    lettura della camera Intel RealSense (colore + profondità allineata)
│   ├── prova_realsense.py     prova veloce della RealSense prima di registrare
│   ├── registra_audio.py      registrazione del microfono sincronizzata con il video
│   ├── importa_orologio.py    smartwatch (zip di Sensor Logger) -> polso e battito, allineati al video
│   ├── estrai_da_video.py     video -> viso + orientamento della testa, mani (e corpo/profondità, se mancano)
│   ├── estrai_emozioni.py     video -> emozioni, valenza e attivazione
│   ├── misure.py              tutte le misure, usate da tutte le analisi
│   ├── analisi_sessione.py    riepilogo di sessioni intere + grafico di confronto
│   ├── analisi_finestre.py    misure ogni N secondi -> "tabella delle finestre"
│   ├── elabora.py             comando unico: esegue i passaggi che mancano su uno o più video
│   ├── stabilita.py           quanto sono stabili nel tempo i punti di MediaPipe (scatti, raffiche, tremolio)
│   └── yasar.py               dataset di Yasar et al. -> tabella delle finestre con la fatica (Borg)
├── data/                      registrazioni (non vanno su Git)
└── models/                    modelli scaricati (non vanno su Git)
```

## Installazione (Windows, una volta sola)

1. Apri la cartella `tesi-hrc` in Visual Studio Code (**File → Apri cartella**).
2. Installa l'estensione **Python** di Microsoft, se non c'è già.
3. Apri il terminale di VS Code (**Terminale → Nuovo terminale**) e crea l'ambiente:

   ```
   conda create -n tesi python=3.12 -y
   conda activate tesi
   pip install -r requirements.txt
   python scarica_modelli.py
   ```

4. Di' a VS Code di usare questo ambiente: `Ctrl+Shift+P` → **Python: Select Interpreter** → scegli `tesi`.

Se il terminale dice che `conda` non è riconosciuto, apri invece **Anaconda Prompt** dal menu Start,
spostati nella cartella con `cd percorso\della\cartella\tesi-hrc` ed esegui gli stessi comandi.

## Uso

### 1. Registrare una sessione

Si apre una finestra con il video. Durante la registrazione premi **SPAZIO** per segnare un evento
(es. inizio e fine di un compito) e **Q** per fermare:

```
python src/acquisizione_pose.py --sessione mattina --video --audio --note "KSS 3, ore 9"
```

- `--video` salva il video grezzo: serve per estrarre viso, mani ed emozioni.
- `--audio` registra il microfono; a schermo compare il livello del suono.
  Per un microfono diverso da quello predefinito: `python -m sounddevice`, poi `--microfono <numero>`.

### 2. Registrare anche con lo smartwatch (facoltativo)

Serve l'app **Sensor Logger** sul telefono Android e sull'orologio Wear OS (es. Galaxy Watch4), con i
sensori dell'orologio attivi (Heart Rate, Wrist Motion). Una volta sola: sul telefono, batteria di Sensor
Logger "Senza restrizioni"; sull'orologio, permesso "Sensori del corpo" e cinturino ben aderente.

1. Sveglia l'orologio e apri Sensor Logger **sull'orologio**; avvia la registrazione (dal telefono o dall'orologio).
2. Aspetta circa 30 secondi: il battito compare nei dati dopo circa 20 secondi (sull'orologio la schermata
   di Sensor Logger mostra solo il tempo, non il battito).
3. Avvia la webcam: `python src/acquisizione_pose.py --sessione prova --video`
4. Aspetta circa 10 secondi con le mani ferme.
5. **Scuoti il polso con l'orologio 3 volte davanti alla webcam**: servirà ad allineare (il programma trova le scosse da solo, non serve premere SPAZIO).
6. Svolgi il compito, con la webcam sempre ferma. Alla fine premi Q sulla webcam,
   aspetta 10 secondi e ferma Sensor Logger.
7. Prima di esportare, apri la registrazione nel telefono e controlla che i sensori "Watch" coprano
   tutta la durata (se mancano, aspetta un minuto: l'orologio può inviarli in ritardo).
8. Esporta in formato CSV (zip), copia lo zip sul PC e importalo nella sessione:

```
python src/importa_orologio.py percorso\dello\zip.zip --sessione data/20261031_101500_prova
```

Lo script porta i dati a 50 campioni al secondo, tratta il battito "0" come dato mancante e allinea
l'orologio al video: prima con l'ora esatta, poi con le scosse del polso. Stampa lo sfasamento trovato
e la correlazione (sopra 0,3 l'allineamento è affidabile). Avvisa se l'orologio copre meno del 90% della
registrazione webcam o se le scosse non sono nei suoi dati. Senza `--sessione` crea una sessione di solo orologio.

### 3. Elaborare i video (comando unico)

```
python src/elabora.py data/*.mp4 --persona P01 --etichetta riposata
```

Per ogni video esegue solo i passaggi che mancano: posa, profondità, viso, testa e mani; emozioni;
misure su finestre di 30 secondi (file `*_finestre.csv`), comprese quelle dell'orologio se è stato importato.
Le sessioni registrate con le versioni precedenti ottengono la profondità rielaborando il video. Stampa anche un controllo di qualità
(fotogrammi al secondo e "salti" tra fotogrammi). Con `--forza` rifà tutto.
Il modello delle emozioni si scarica da solo al primo uso (circa 15 MB).

### 4. Analizzare

Riepilogo di sessioni intere, con grafico:

```
python src/analisi_sessione.py data/*_mattina_pose.csv data/*_sera_pose.csv
```

Tabella delle finestre di più sessioni insieme (per la profilazione):

```
python src/analisi_finestre.py data/*_pose.csv --persona P01 --etichetta riposata
python src/analisi_finestre.py --elenco elenco_sessioni.csv --finestra 30
```

L'elenco è un CSV con le colonne `file, persona, etichetta`, una riga per sessione
(`file` = un qualunque file della sessione, anche il video). Le finestre in cui la persona
si vede per meno di metà del tempo vengono scartate.

### 5. Dataset di Yasar et al. (fatica del braccio)

Scarica `WSD4FEDSRM.zip` da https://zenodo.org/records/8415066 (licenza CC BY 4.0), estrailo
**fuori da OneDrive** e poi:

```
python src/yasar.py C:\percorso\WSD4FEDSRM
python src/yasar.py C:\percorso\WSD4FEDSRM --sensore Hand
```

Crea `data/yasar_finestre.csv` (finestre di 10 s con il valore Borg e le misure del polso) e stampa
quanto ogni misura segue la fatica nella stessa persona. Da citare: Yasar M.N. et al., "A dataset for
fatigue estimation during shoulder internal and external rotation movements using wearables",
Scientific Data (2024), doi:10.1038/s41597-024-03254-8.

### 6. Stabilità dei punti del corpo

Le stime da webcam ogni tanto "sbarellano": un punto salta in un posto sbagliato per uno o più fotogrammi.
Per misurarlo si registra una sequenza divisa in tratti (SPAZIO all'inizio di ogni tratto, Q alla fine):

```
python src/acquisizione_pose.py --sessione stabilita --video
python src/estrai_da_video.py data/<prefisso>_stabilita.mp4
python src/stabilita.py data/<prefisso>_stabilita_pose.csv --segmenti ferma lenti veloci complessi --video
```

Per naso, spalle, gomiti e polsi, e per ogni tratto, lo script conta gli **scatti** (il punto salta via e torna) e,
per i polsi, gli **errori di posizione** (il polso del corpo è lontano dalla mano vista dal modello delle mani);
li raggruppa in raffiche di fotogrammi consecutivi (1, 2–4, 5–9, 10 o più), misura il tremolio quando si sta ferme e
quanto spesso MediaPipe dichiara il punto poco visibile. Crea `*_stabilita.csv`, un grafico `*_stabilita.png` con gli
errori in rosso e, con `--video`, `*_scheletro.mp4`: il video con lo scheletro disegnato (verde = normale,
giallo = poco visibile, rosso = anomalo, cerchio azzurro = polso secondo il modello delle mani),
per controllare a occhio se gli errori segnalati sono veri.

### 7. Camera Intel RealSense (colore + profondità)

La RealSense D435if, oltre al colore, misura la distanza di ogni pixel dalla camera. Va collegata a una
porta **USB 3** (su USB 2 spesso non funziona) e serve la libreria: `pip install pyrealsense2`.
Prima di registrare, una prova veloce (finestra di 10 secondi, poi salva una foto colore + profondità in `data/`):

```
python src/prova_realsense.py
```

Per registrare si usa lo stesso script di sempre con `--realsense`; con `--profondita` salva anche
l'immagine di profondità di ogni fotogramma:

```
python src/acquisizione_pose.py --sessione prova --realsense --video --profondita
```

Oltre ai file di sempre crea `*_pose3d_camera.csv` (i punti del corpo in metri, **misurati** con la profondità)
e la cartella `*_profondita/`. La camera va messa ad almeno 30–40 cm dalla zona di lavoro: più vicino la
profondità manca.

**Per le sessioni del task: `--posa-dopo`.** Cercare la posa mentre si salvano video, profondità e audio
può rallentare il computer: il 12/12 la registrazione è scesa a 15 fotogrammi al secondo (la camera ne dava
30, il programma ne elaborava uno ogni due). Con `--posa-dopo` durante la registrazione si salvano solo
video, profondità e audio, e la posa si estrae dopo:

```
python src/acquisizione_pose.py --sessione normale1 --realsense --video --profondita --audio --posa-dopo --dati C:\datiTesi\registrazioni
python src/estrai_da_video.py C:\datiTesi\registrazioni\<prefisso>.mp4
```

Il secondo comando crea `*_pose.csv`, `*_pose3d.csv`, `*_pose3d_camera.csv` (dalla cartella `*_profondita/`),
`*_mani.csv` e `*_viso.csv`. Alla fine della registrazione lo script dice quanti fotogrammi della camera non
sono stati registrati: deve restare vicino a 0.

### 8. Task con i blocchetti: dividere la sessione nelle prove

Ogni prova comincia e finisce con un battito di mani. Dopo `estrai_da_video.py`:

```
python src/dividi_prove.py C:\datiTesi\registrazioni\<prefisso>
```

Trova i battiti nell'audio e scarta i colpi dei blocchetti (più energia sotto 1000 Hz, oppure polsi lontani
nel video, oppure troppo vicini a un battito più forte). I margini sono stretti: guarda sempre l'immagine di
controllo e, se un suono è stato classificato male, rilancia con `--escludi <secondi>` o `--includi <secondi>`
(`--includi` trova anche un battito troppo leggero per la soglia, cercando il suono più forte entro ±0,5 s). Crea `*_prove.csv` (inizio, fine, durata, configurazione, ordine del
post-it, errore voluto di ogni prova), `*_battiti.csv` e `*_battiti_controllo.jpg` (un fotogramma per ogni
suono forte: verde = battito, rosso = scartato) per il controllo a occhio. Gli errori voluti di ogni sessione
sono scritti nel piano all'inizio dello script.

### 9. Task con i blocchetti: misure per ogni prova

```
python src/misure_prove.py C:\datiTesi\registrazioni\<prefisso1> C:\datiTesi\registrazioni\<prefisso2> ... --tutte C:\datiTesi\registrazioni\misure_prove_tutte.csv
```

Per ogni prova: durata, velocità del polso destro nell'immagine (in larghezze di spalle), pause, sotto-movimenti
per blocchetto, sguardi verso sinistra, episodi e tempo con una mano sopra la scatola e secondi di "mano che gioca"
(se c'è `*_scatola.csv`, vedi sotto) e, se c'è l'orologio, rotazione del polso e battito. Crea `*_misure_prove.csv`.

Prima, per la scatola (una volta per sessione, circa un minuto e mezzo):

```
python src/scatola.py C:\datiTesi\registrazioni\<prefisso>
```

Trova la scatola nell'immagine (mediana di 40 fotogrammi, zona color legno più grande) e la sua distanza dalla
camera, poi per ogni fotogramma decide se una mano è sopra la scatola: il palmo deve essere nella colonna della
scatola e, con la profondità, a −50…+175 mm dalla sua faccia (una mano appoggiata al tavolo dietro la scatola sta
nello stesso punto dell'immagine ma 200–500 mm più lontano). Calcola anche la "mano che gioca": sopra la scatola, dita
che si muovono rispetto al palmo con il palmo quasi fermo (la mano infila o sistema il blocchetto). Se `*_scatola.csv`
c'è già, ricalcola solo questa parte in pochi secondi (`--ricalcola` rifà tutto). Crea `*_scatola.csv`, `*_scatola.json` e
`*_scatola_controllo.jpg` (rettangolo della scatola: da guardare).

### 10. Pipeline 1.0: dai segnali a un valore

```
python src/pipeline.py C:\datiTesi\registrazioni
python src/pipeline.py C:\datiTesi\registrazioni --ablazioni
python src/pipeline.py C:\datiTesi\registrazioni --senza audio viso
```

Usa tutte le sessioni della cartella che hanno `*_prove.csv`. Taglia ogni prova in finestre di 2 s (ogni 0,5 s),
calcola le misure di ogni modulo (contesto, esperienza, corpo, profondità, mani, scatola, testa, viso, audio,
polso, battito) e stima per ogni finestra **quanti secondi mancano alla fine della prova**. Confronta tre modelli
(mediana della configurazione senza sensori, regressione ridge, gradient boosting) addestrando su tutte le
sessioni tranne una e provando su quella, a turno. Con `--ablazioni` toglie un modulo alla volta e prova
ogni modulo da solo insieme al contesto. `--senza` spegne dei moduli. Le finestre si calcolano la prima volta
e si riusano (`--ricalcola` per rifarle). Scrive in `<cartella>\pipeline`: `finestre_*.csv`, `previsioni.csv`,
`risultati_modelli.csv`, `ablazioni.csv`, `grafico_sessione.png`, `grafico_ablazioni.png`.

### 11. Spazio di incorporazione comune (rete neurale)

Serve PyTorch (`pip install torch`). Dopo `pipeline.py` (usa le stesse finestre per il confronto):

```
python src/spazio_comune.py C:\datiTesi\registrazioni
python src/spazio_comune.py C:\datiTesi\registrazioni --ablazioni
```

Porta ogni segnale a 10 valori al secondo per ogni prova (posizioni dei punti, valori del viso, volume, orologio:
niente misure calcolate a mano), lo passa a una piccola rete convolutiva causale con convoluzioni dilatate (tipo
WaveNet, guarda solo gli ultimi ~6 s) che produce un vettore di 16 numeri, fa la media dei vettori dei segnali
disponibili (spazio comune) e stima i secondi che mancano alla fine della prova. Stessa valutazione di
`pipeline.py` (addestra su 5 sessioni, prova sulla sesta), ripetuta con 3 semi. È lento: circa 8 minuti con tutti
i moduli su 2 processori, e ogni prova di `--ablazioni` altrettanto (le ablazioni si salvano una alla volta e
riprendono da dove erano arrivate). Scrive in `<cartella>\pipeline`: `sequenze_10hz.npz`,
`previsioni_spazio_comune.csv`, `risultati_spazio_comune.csv`, `ablazioni_spazio_comune.csv`.

## Le misure

| Gruppo | Misure |
| --- | --- |
| Qualità | fotogrammi al secondo, salto massimo tra due fotogrammi, numero di salti oltre 0,5 s |
| Corpo | velocità delle mani (polsi), % di tempo con le mani ferme, altezza della testa sopra le spalle |
| Arti (metri) | angolo medio dei gomiti e sua variabilità, elevazione delle braccia, % braccia alzate (> 45°), allungamento delle braccia, quanto i polsi stanno davanti alle spalle, inclinazione del busto (se le anche si vedono), velocità dei polsi in m/s (media e 95° percentile), variazione di velocità |
| Viso | ammiccamenti al minuto, % occhi chiusi, chiusura media degli occhi, sguardo in basso, sbadigli |
| Testa | inclinazione media su/giù (pitch) e variabilità di pitch, yaw e roll |
| Mani | % di tempo con le mani visibili, velocità della punta dell'indice |
| Emozioni | emozione prevalente, % neutro, valenza e attivazione medie |
| Audio | silenzio digitale %, rumore di fondo, livello medio, picco, % suoni sopra il fondo |
| Polso (orologio) | rotazione media e 95° percentile (rad/s), % polso fermo, variabilità dell'accelerazione, accelerazione senza gravità |
| Battito | battito medio e variabilità, % letture valide |

Le distanze del corpo nell'immagine sono divise per la larghezza delle spalle, quelle delle mani per la
grandezza della mano: così non dipendono dalla distanza dalla webcam. Le misure degli arti usano
la posa in metri stimata da MediaPipe: è una stima da una sola telecamera, adatta a confrontare
la stessa persona nel tempo più che a misure assolute.
Le velocità non vengono calcolate attraverso un "salto" tra fotogrammi.

## Cosa contengono i file di una sessione

- `*_pose.csv`: una riga per fotogramma con il tempo `t_s` e, per ognuno dei 33 punti del corpo,
  `x` e `y` (posizione nell'immagine, da 0 a 1), `z` (profondità relativa) e `vis` (visibilità, da 0 a 1).
- `*_pose3d.csv`: gli stessi 33 punti in **metri** ("world landmarks" di MediaPipe), con l'origine a metà
  tra le anche: `x` verso destra dell'immagine, `y` verso il basso, `z` più piccolo = più vicino alla webcam.
- `*_pose3d_camera.csv` (solo RealSense): i 33 punti in metri misurati con la profondità della camera, nel
  sistema della camera: `x` verso destra, `y` verso il basso, `z` distanza dalla camera. Celle vuote dove la
  profondità manca (punto fuori dall'immagine, troppo vicino, superficie che non riflette). `frame_camera` è il
  numero di fotogramma della camera: se salta, la camera ha perso dei fotogrammi.
- `*_profondita/` (solo RealSense con `--profondita`): un PNG a 16 bit per fotogramma, con la distanza in
  millimetri, allineato all'immagine a colori. Gli intrinseci della camera sono in `*_info.json`.
- `*_tempi.csv`: per OGNI fotogramma del video, il tempo `t_s` e (RealSense) il numero `frame_camera`.
- `*_eventi.csv`: i momenti in cui hai premuto SPAZIO.
- `*_viso.csv`: per ogni fotogramma, i 52 valori del viso da 0 a 1 (es. `eyeBlinkLeft` = palpebra chiusa,
  `jawOpen` = bocca aperta) e l'orientamento della testa in gradi: `testa_pitch` (su/giù:
  positivo = testa abbassata, negativo = testa alzata; lo zero dipende dall'altezza della webcam),
  `testa_yaw` (destra/sinistra), `testa_roll` (testa inclinata).
- `*_mani.csv`: per ogni mano visibile, i 21 punti `p0` ... `p20` (p0 = polso, p4 = punta del pollice,
  p8 = punta dell'indice).
- `*_emozioni.csv`: un fotogramma ogni 5, con l'emozione prevalente, le probabilità di 8 emozioni,
  la valenza (espressione positiva o negativa) e l'attivazione (intensità).
  Modello: EmotiEffLib `enet_b0_8_va_mtl`, addestrato sul dataset AffectNet.
- `*_finestre.csv`: le misure ogni 30 secondi.
- `*_info.json`: durata, fotogrammi al secondo, note, versioni usate e ora esatta di inizio (`inizio_epoch_s`);
  con la RealSense anche `fotogrammi_camera_saltati`; con l'audio il nome del `microfono` e `audio_picco_dbfs`
  (il suono più forte registrato: se resta sotto -30 dBFS l'audio è quasi muto).
- `*_orologio.csv`: smartwatch a 50 campioni al secondo: `acc_*` accelerazione con la gravità (m/s²),
  `lin_*` senza gravità, `gyr_*` rotazione (rad/s), `grav_*` direzione della gravità; `t_s` sullo stesso
  orologio del video, `t_epoch` ora esatta. Vuoto (NaN) dove mancano dati.
- `*_battito.csv`: battito cardiaco (bpm) circa ogni secondo; vuoto dove l'orologio non l'ha letto.
- `*_orologio_info.json`: telefono, sfasamento trovato con le scosse, correlazione, % dati presenti.
- `*.mp4`: il video grezzo. `*.wav`: l'audio (16 kHz, mono).
- `*_audio_tempi.csv`: per ogni blocco di 100 ms di audio, il tempo del suo primo campione sullo stesso orologio del video.

## Consigli per registrare

- Webcam ferma, inquadratura dalla vita in su, con viso, spalle e mani sempre visibili.
- Luce frontale, non alle spalle.
- Stesso compito, stessa posizione e stessa inquadratura in tutte le sessioni.
- Windows: lasciare **disattivati i "Miglioramenti audio"** del microfono (Impostazioni → Sistema → Audio → Input).
  Altrimenti la soppressione del rumore azzera i silenzi. Il controllo `silenzio_digitale_%` deve restare vicino a 0.
- Evitare che altri programmi pesanti (o la sincronizzazione di OneDrive) lavorino durante la registrazione:
  causano "salti" tra fotogrammi.

## Problemi frequenti

- **"Non riesco ad aprire la webcam"**: chiudi le altre app che la usano (Teams, Zoom) o prova `--camera 1`.
- **"Nessuna RealSense collegata"** o la camera va a scatti: usa una porta USB 3 (spesso blu o con il simbolo SS)
  e il cavo in dotazione; chiudi altri programmi che la usano (per esempio RealSense Viewer).
- **"Modello non trovato"**: esegui `python scarica_modelli.py`.
- **L'orologio ha buchi nei dati o il battito è sempre 0**: il Galaxy Watch spegne lo schermo appena si gira
  il polso, e a schermo spento Sensor Logger smette di registrare (dati a spezzoni di pochi secondi, battito 0).
  Soluzione verificata il 13/12: nelle impostazioni dell'orologio, **Orientamento → polso opposto** a quello su
  cui lo porti; così lo schermo resta acceso (prova di 146 s: nessun buco, ~58 campioni al secondo, battito
  presente dopo ~20 s). Inoltre: batteria di Sensor Logger "Senza restrizioni" sul telefono, permesso "Sensori
  del corpo" sull'orologio, cinturino aderente, telefono vicino.
- **"Allineamento incerto"**: all'inizio scuoti il polso 3 volte ben visibile alla webcam; se serve,
  indica lo sfasamento a mano con `--sfasamento`.
- **Errore di installazione di mediapipe**: controlla di essere nell'ambiente `tesi` (`conda activate tesi`) con Python 3.12.
