# Diario di bordo

Le decisioni di progetto più importanti, con il motivo. Le voci più recenti sono in alto.

## Dicembre 2026 – Incontro 6: task di assemblaggio e camera RealSense

- Presenti il relatore e i colleghi di robotica (prof. Andrea Gasparri, Martina Lippi).
- Obiettivo della tesi: confrontare tre comportamenti del robot (fisso, modello comune a tutti, profilo
  individuale) e mostrare che l'adattamento alla singola persona migliora qualcosa (tempo, errori, interruzioni).
- **Task**: assemblaggio semplice in un'area piccola e fissa, senza occlusioni, a spezzoni di pochi secondi:
  accoppiare o impilare pochi oggetti, con 2–3 configurazioni e difficoltà diverse. Si simulano fatica,
  distrazione ed errori (pezzi disallineati). Il robot entra in un secondo momento (es. passaggio dei pezzi).
- **Camera**: Intel RealSense D435if (prestata dal laboratorio di robotica) al posto della webcam, per avere la
  profondità misurata. Aggiunti `camera_realsense.py`, `prova_realsense.py` e l'opzione `--realsense` di
  `acquisizione_pose.py`, che salva i punti del corpo in metri misurati con la profondità
  (`*_pose3d_camera.csv`) e, a richiesta, le immagini di profondità.
- Stabilità: gli scatti isolati si correggono con la mediana; per gli errori lunghi dipende da cosa serve al task.
  Suggerimento di Lippi: misurare all'inizio le lunghezze degli arti della persona e usarle come vincolo.
- Tempi: primi dati con poche configurazioni prima delle feste; da gennaio prove in laboratorio con il robot.

## 11–12 novembre 2026 – Analisi di stabilità dei punti

- Strumento `stabilita.py`. Due tipi di errore, come chiesto dal prof (scatti isolati o errori consecutivi):
  - **scatti**: il punto salta in un posto sbagliato e torna (salto più veloce di 30 larghezze delle spalle al
    secondo, oppure distanza oltre 0,4 larghezze delle spalle dalla mediana di 9 fotogrammi);
  - **errori di posizione dei polsi**: il polso resta in un posto sbagliato per più fotogrammi. Si trovano
    confrontando il polso del corpo con una seconda stima indipendente, il modello delle mani di MediaPipe
    (polso della mano a più di 0,5 larghezze delle spalle).
  Gli errori consecutivi si contano come raffiche (1, 2–4, 5–9, 10 o più fotogrammi); nei tratti fermi si misura il
  tremolio. Si escludono 2 s all'inizio e alla fine di ogni tratto (passaggi tra un tratto e l'altro).
- Taratura: le soglie degli scatti sono state scelte confrontandole con il modello delle mani su due registrazioni.
  Soglie più basse segnalavano soprattutto movimenti veri (precisione 10–20%); con quelle scelte quasi tutti gli scatti
  segnalati sono errori veri. Un controllo sulla lunghezza delle ossa nella posa in metri è stato provato e scartato:
  la posa in metri di MediaPipe non mantiene costante la lunghezza delle ossa, e il 98% delle segnalazioni era falso.
- Tre registrazioni con luce diversa (seduta senza scrivania, inquadrati testa, mani e metà busto; tratti: ferma,
  movimenti lenti, veloci, complessi con braccia incrociate, mani al viso o dietro la testa, mani sovrapposte,
  rotazioni del busto). Percentuali di fotogrammi con errori di posizione dei polsi, rispetto al modello delle mani:

| | Prova 1 (lampadina, 11/11) | Prova 2 (soffitto, 11/11) | Prova 3 (luce del giorno, 12/11) |
| --- | --- | --- | --- |
| Fotogrammi al secondo | 14,9 | 18,4 | 29,2 |
| Naso e spalle | nessun errore; tremolio 0,2–0,4 cm | nessun errore; tremolio 0,2–0,3 cm | nessun errore; tremolio 0,2–0,3 cm |
| Gomiti | nessuno scatto; tremolio 0,5–1,0 cm | nessuno scatto; tremolio 0,4–0,6 cm | quasi nessuno scatto; tremolio 0,5 cm |
| Polsi, movimenti lenti | 0–2% | 0% | 0% |
| Polsi, movimenti veloci | 0–0,6% | 0–0,2% | 0–1,7% (scatti di 1 fotogramma) |
| Polsi, movimenti complessi | 4–13%, raffiche fino a 8 fotogrammi | 2–3%, fino a 6 | 1,7–2,4%, fino a 16 |
| Errori trovati dalla sola traiettoria | 2 su 45 | 3 su 14 | 22 su 36 (precisione 0,79) |
| Errori segnalati dalla visibilità di MediaPipe | 0 su 45 | 0 su 14 | 1 su 36 |

- Controllo a occhio su alcuni fotogrammi segnalati, nei video con lo scheletro (16 della prova 2, 9 della prova 3):
  negli scatti dei movimenti veloci il polso finisce per un fotogramma in basso, vicino al gomito, mentre la mano è
  in alto (prova 3); nei movimenti complessi, con la mano davanti alla bocca, il polso resta per alcuni fotogrammi
  sul petto mentre il modello delle mani lo mette correttamente vicino al mento (prova 2, 91,7–92,9 s).
- Cosa significa:
  - testa, spalle e gomiti sono stabili in tutte le condizioni;
  - gli errori riguardano i polsi, soprattutto nei movimenti complessi (occlusioni, mani vicino al viso o alla testa);
  - la luce conta: da 15 a 29 fotogrammi al secondo gli errori nei movimenti complessi scendono da 4–13% a circa 2%;
  - con buona luce gli errori diventano più spesso scatti brevi, che si trovano anche dalla sola traiettoria (61%);
    con poca luce sono soprattutto errori di posizione prolungati, che si vedono solo con una seconda stima;
  - la visibilità dichiarata da MediaPipe non serve a riconoscerli.
- Proposta di correzione a valle: (1) quando il modello delle mani vede la mano e non è d'accordo, si usa il suo polso;
  (2) gli scatti isolati si sostituiscono con la mediana dei fotogrammi vicini; (3) i brevi tratti senza stima
  affidabile (fino a circa 0,5 s) si interpolano; (4) le finestre con tratti più lunghi si segnalano come poco affidabili.
- Condizioni di registrazione da usare d'ora in poi: luce frontale o del giorno, almeno 25 fotogrammi al secondo.

## 11 novembre 2026 – Incontro 4: qualità dei segnali prima dei modelli

- Indicazioni del prof:
  - analizzare la **stabilità dei punti di MediaPipe nelle sequenze**: quanto spesso un punto ha uno scatto
    improvviso ("sbarella") e soprattutto se gli errori sono isolati o consecutivi (molti fotogrammi sbagliati
    di seguito), con movimenti anche complessi e lo scheletro disegnato sul video. In base al risultato si
    sceglie come correggerli (filtri o altri algoritmi a valle);
  - solo **webcam normale**, niente telecamere di profondità;
  - sensori fissati: **webcam, microfono, smartwatch** (eventualmente una webcam esterna);
  - una **pipeline separata per ogni tipo di dato**, poi unione su finestre di tempo comuni (late fusion) con modelli
    semplici (scikit-learn o PyTorch), usando il più possibile progetti già consolidati;
  - una **scheda descrittiva dei dati** (tipo di dato, grezzo o elaborato, frequenza, formato, timestamp e
    sincronizzazione, durata delle sessioni e numero di persone, etichette, dati mancanti e qualità);
  - **dataset pubblici**: continuare a cercarli, utili per provare le architetture, non come sviluppo finale;
  - più avanti: scegliere **1–2 casi di studio** molto diversi (es. fatica, stress), raccogliere dati prima a casa e
    poi in un ambiente controllato con più persone.
- Tool indicati dal prof da valutare: OpenCV + MediaPipe (in uso), librosa o openSMILE (audio), NeuroKit2 (segnali
  fisiologici), Pandas/Polars e SciPy (pulizia, sincronizzazione, finestre), tsfresh (caratteristiche delle serie
  temporali), late fusion con scikit-learn o PyTorch; eventualmente un modello linguistico o visione-linguaggio.
- Prossimi passi: analisi di stabilità (`stabilita.py`), scheda dei dati.

## 4 novembre 2026 – Verifica degli angoli delle braccia

- Webcam del portatile con lo schermo inclinato in avanti per inquadrare anche la scrivania. In una prova di 40 s
  di spostamento di oggetti, spalle, gomiti e polsi sono visibili nel 100% dei fotogrammi.
- Braccia orizzontali (in avanti e a T): elevazione misurata 83–99° (attesa circa 90°); gomito con braccio teso
  163–168° (atteso circa 170–180°).
- Gomiti a 90° con gli avambracci sopra la scrivania: gomito misurato 105–120° (sovrastima di circa 15–30°).
- Braccia tese verso la webcam: gomito 132–142°, elevazione 36–49°. La stima peggiora quando le braccia puntano
  verso la telecamera o escono in parte dall'inquadratura. Da seduta, con le braccia lungo i fianchi, le mani
  escono dall'immagine e i valori mancano.
- Conclusione: gli angoli assoluti stimati da una sola webcam hanno errori sistematici di 15–30°. Con la webcam
  ferma l'errore resta simile nel tempo, quindi conta il cambiamento rispetto alla stessa persona, non il valore assoluto.

## 31 ottobre 2026 – Smartwatch: sincronizzazione con il video e controlli

- Problemi incontrati con Sensor Logger e soluzioni:
  - uno zip esportato troppo presto conteneva solo i metadati (l'orologio non aveva ancora inviato i dati):
    messaggio d'errore esplicito;
  - in una prova l'orologio aveva registrato solo 6,6 s su 57: ora `importa_orologio.py` avvisa se l'orologio copre
    meno del 90% della registrazione webcam. Procedura: aprire Sensor Logger sull'orologio e aspettare che mostri il
    battito prima di avviare la webcam; alla fine aspettare qualche secondo prima di fermare e di esportare.
- **Allineamento fine con le scosse del polso**: l'orologio trova da solo la scossa (picco di rotazione nei primi
  120 s) e la confronta con la velocità del polso vista da MediaPipe solo in quel tratto (±3 s). Motivo: nel resto
  della registrazione la webcam vede spostamenti del polso che l'orologio, che misura rotazioni, non vede allo stesso modo.
  La velocità del polso nel video viene ripulita con una mediana mobile; uno sfasamento al limite dell'intervallo di
  ricerca viene scartato; serve che nei dati dell'orologio ci sia davvero una scossa (rotazione > 3 rad/s).
- Prova vera: scossa trovata tra 13,05 e 14,23 s, polso destro (confermato: l'orologio è sul polso destro),
  sfasamento +0,06 s (orologi di PC e telefono quasi coincidenti), correlazione 0,64. Su dati sintetici costruiti
  da una registrazione vera, sfasamenti di −0,40, −1,20 e +2,30 s ritrovati esattamente.
- `estrai_da_video.py` ed `estrai_emozioni.py` scrivono in file `*.parziale` e li rinominano solo a lavoro finito:
  se l'elaborazione si interrompe non restano file incompleti con il nome di quelli veri.
- La webcam deve restare ferma per tutta una sessione: spostarla cambia la "verticale" vista da MediaPipe e quindi
  gli angoli di braccia e busto.

## 30 ottobre 2026 – Arti, smartwatch e dataset pubblici (indicazioni dell'incontro 3)

- **Posa in metri**: si salvano anche i "world landmarks" di MediaPipe (`*_pose3d.csv`, origine tra le anche),
  stimati dalla sola webcam. Motivo: angoli e velocità degli arti in unità reali, senza altre librerie. Le
  registrazioni precedenti li ottengono rielaborando il video.
- **Misure degli arti**: angolo dei gomiti e sua variabilità, elevazione delle braccia, % braccia alzate (> 45°),
  allungamento delle braccia, distanza dei polsi davanti alle spalle, inclinazione del busto (solo se le anche si
  vedono), velocità e variazione di velocità dei polsi in m/s.
- **Smartwatch**: Samsung Galaxy Watch4 con l'app **Sensor Logger** (Android/Wear OS): accelerometro, giroscopio,
  gravità e orientamento del polso, battito. Prime prove: buchi fino a 8 s e battito sempre 0, risolti con batteria
  "senza restrizioni", permesso "sensori del corpo" e cinturino aderente; poi dati presenti circa al 100%.
  I campioni arrivano circa 80 volte al secondo e non regolari: ricampionati a **50 Hz**; battito 0 = dato mancante.
- **Allineamento orologio–video** in due passi: ora esatta (`inizio_epoch_s` in `*_info.json`) e scosse del polso.
- **Dataset pubblici** (richiesta dell'incontro 3): non esiste un dataset con corpo, fatica e stessa persona nel tempo.
  - **Yasar et al., Scientific Data 2024** (WSD4FEDSRM, Zenodo, CC BY 4.0): 34 persone, rotazioni della spalla fino
    allo sfinimento, sensori di movimento su mano/avambraccio/braccio, scala di Borg ogni 10 s. Scaricato e letto con
    `yasar.py` con le stesse misure del polso dello smartwatch: la rotazione media dell'avambraccio cala del 13,5%
    dall'inizio alla fine (concorde con la fatica nel 76% delle prove). In questo protocollo fatica e tempo crescono
    insieme: da tenere presente nella scelta dei casi di studio.
  - **OperatorEYEVP** (Sensors 2023, operatori al computer registrati 3 volte al giorno): link non più attivi, dati
    chiesti agli autori il 30 ottobre.
  - Valutati e non scaricati: UTA-RLDD (sonnolenza, solo viso), SWELL-KW (stress d'ufficio, solo misure già estratte),
    DMD e UL-DD (guida), PERSIST (squat, su richiesta), NTU RGB+D 120 (azioni tra cui malesseri simulati, su richiesta).

## 30 ottobre 2026 – Verifica dell'orientamento della testa

- Prova 1 (muovendo solo gli occhi): `testa_pitch` quasi fermo (tra 1° e 5°).
  Corretto: l'angolo misura la testa, non lo sguardo (lo sguardo è nei valori `eyeLook*` del viso).
- Prova 2 (muovendo la testa, medie ogni 5 s): dritto −7,2° → giù +23,4° → passaggio −8,0° → su −32,0° → dritto −1,4°;
  `testa_yaw` sempre entro ±1,2°.
  **Convenzione: pitch positivo = testa abbassata, negativo = testa alzata.** Escursione di circa 55° tra giù e su.
- Lo zero non è assoluto (con la testa dritta ≈ −7°, dipende da dove sta la webcam):
  conta il cambiamento rispetto alla stessa persona.

## 29 ottobre 2026 – Incontro 3

- Il prof chiede di: (1) aggiungere la **profondità** (MediaPipe o modelli monoculari, anche se meno precisi);
  (2) aggiungere **sensori indossabili** (telefono, braccialetto); (3) poi passare all'**analisi di serie temporali**
  per confrontare la stessa persona prima e dopo e riconoscere che qualcosa è cambiato (es. stanchezza);
  (4) cercare **dataset pubblici** etichettati (fatica, malessere, situazioni anomale).
- Dimensione principale per ora: **gli arti**. Si lavora da casa; il laboratorio eventualmente dopo.
- Il camminare non interessa in sé: conta lo stato della persona (stanca, affaticata), non l'attività.
- Dispositivi disponibili: telefono Android e **Samsung Galaxy Watch4** (Wear OS).
- Scenario di registrazione: seduta alla scrivania, parte alta del corpo (braccia, busto, testa) visibile.

## 29 ottobre 2026 – Misure su finestre di tempo

- **Misure su finestre di tempo** (`analisi_finestre.py`, default 30 s, senza sovrapposizione).
  Motivo: serve vedere come la persona cambia nel tempo, non un solo valore per sessione.
  Le finestre in cui la persona è visibile meno di metà del tempo vengono scartate.
- **Un solo modulo per le misure** (`misure.py`), usato sia dall'analisi per sessione sia da quella a finestre.
  Motivo: garantire che le due analisi calcolino le misure esattamente nello stesso modo.
- **Orientamento della testa** (pitch, yaw, roll) dalla matrice di trasformazione del Face Landmarker.
  Motivo: la testa che cade o ciondola è un segnale classico di sonnolenza.
- **Controllo di qualità sui "salti" tra fotogrammi**: in un test c'era una pausa di circa 2 s.
  Le velocità non vengono calcolate attraverso un salto (> 0,5 s), e l'analisi segnala i salti oltre 1 s.
- **Estrazione da video qualunque**: se manca `*_pose.csv` la posa viene estratta dal video; funziona con
  qualunque estensione video. Motivo: poter usare video di dataset pubblici.
- **Comando unico** `elabora.py` che esegue solo i passaggi mancanti.

## 26 ottobre 2026 – Emozioni

- Modello **EmotiEffLib `enet_b0_8_va_mtl`** (EfficientNet-B0 addestrata su AffectNet), versione ONNX, in locale.
  Motivo: progetto già consolidato, leggero, senza PyTorch, dà anche valenza e attivazione continue.
- Verificato con un test (sorriso, poi viso accigliato): felicità con valenza ≈ +0,8; rabbia con valenza ≈ −0,5
  e attivazione alta. Confermato l'ordine delle ultime due uscite (valenza, attivazione).
- Limite: il modello legge l'espressione, non lo stato d'animo (un viso serio può diventare "rabbia").

## 25 ottobre 2026 – Audio

- Registrazione con **sounddevice**, 16 kHz mono, blocchi da 100 ms con il tempo di ogni blocco.
- Problema trovato: i "Miglioramenti audio" di Windows azzeravano i silenzi (44% della registrazione).
  Disattivati; aggiunto il controllo `silenzio_digitale_%`.

## 18 ottobre 2026 – Prima prova della pipeline

- Compito manuale (origami) registrato due volte, la seconda simulando stanchezza, per provare la pipeline
  dall'acquisizione alle misure. Le misure si muovono nella direzione attesa; nessun valore statistico.

## 17 ottobre 2026 – Prima versione

- **MediaPipe** (interfaccia Tasks; la vecchia `mp.solutions` non esiste più nelle versioni recenti)
  per corpo, viso e mani, in locale. Motivo: leggero, tempo reale su CPU, open source.
- Pipeline in tre fasi (acquisizione, estrazione dai video, analisi) e video grezzo sempre salvato,
  per poter estrarre nuovi segnali dalle registrazioni esistenti.
- Misure normalizzate per la larghezza delle spalle e la grandezza della mano.
