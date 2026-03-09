from picamera2 import Picamera2, libcamera
import cv2
import numpy as np
import serial
import time

# ============================
# INIZIALIZZAZIONE CAMERA E SERIAL
# ============================

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)},
    transform=libcamera.Transform(hflip=0, vflip=0)
)
picam2.configure(config)
picam2.start()
picam2.set_controls({"FrameRate": 40})

ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
time.sleep(2)

# ============================
# PARAMETRI IMMAGINE
# ============================

threshold = 110
width = 640
height = 480
width_center = width // 2
col_width = width // 3

# ROI line-following
side_w = width // 4
center_start = side_w
center_end = width - side_w
row_h = int(height * 0.7)

# ROI SUD (per zig-zag: cerca la linea nella parte bassa del frame)
row_h_sud = int(height * 0.55)

# ============================
# PARAMETRI COMPORTAMENTO
# ============================

area_threshold = 500
smoothing_alpha = 0.4
centroid_deadzone = 25        # ridotta da 40 per curve più reattive

CMD_CURVA_SX = "CURVA_STRETTA_SX\n"
CMD_CURVA_DX = "CURVA_STRETTA_DX\n"

# ============================
# UTILITY
# ============================

def get_area(mask):
    return cv2.countNonZero(mask)

def get_centroid_x(mask):
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"])

# ============================
# VARIABILI DI STATO
# ============================

last_command = None
smoothed_cx_strip = width_center

# Storia centroidi: memorizza le ultime N posizioni X del pallino
# Usata per calcolare direzione e velocità con media pesata esponenziale
CENTROID_HISTORY_LEN = 8
centroid_history = []          # lista di (cx_abs, peso) per media pesata
last_centroid_direction = None # "SX" o "DX" calcolato dalla storia
last_centroid_speed = 0        # velocità media pesata (px/frame), positivo=DX, negativo=SX

# Contatore frame consecutivi senza linea (migliora 2: attivazione ritardata)
FRAMES_LOST_THRESHOLD = 4      # quanti frame deve mancare la linea prima di attivare GREEN
frames_lost_count = 0

# Rotazione normale
in_rotate_state = False
rotate_direction = None
rotate_min_frames = 6
rotate_max_frames = 60
rotate_frames_sent = 0

post_rotate_hold = 8
post_rotate_remaining = 0

# Dead-end RCJ
double_nord_rotate = False
double_nord_min_frames = 8
double_nord_frames = 0
double_nord_max_frames = 120

# Marker verdi RCJ (contorni)
MIN_GREEN_AREA = 80
MAX_GREEN_AREA = 900
GREEN_Y_MIN = 0
GREEN_Y_MAX = int(height * 0.35)

# ROI STATICHE PER MARKER VERDI DIREZIONALI (SIMMETRICHE)
GREEN_ROI_W = 70
GREEN_ROI_H = 70
GREEN_ROI_Y = int(height * 0.50)

offset_from_center = 100

GREEN_SX_X = width_center - offset_from_center - GREEN_ROI_W
GREEN_DX_X = width_center + offset_from_center

GREEN_STATIC_THRESHOLD = 250

# ============================
# COOLDOWN COMANDI SPECIALI
# ============================

GREEN_COOLDOWN_MS = 400
_last_special = None
_last_send_time = 0

# ============================
# MODALITÀ SILENZIOSA DOPO GREEN
# ============================

green_silence_until = 0       # silenzio dopo marker verdi reali

# Recupero curva stretta: gira finché non vede la linea nera
in_recover_state = False      # True = sta girando per recuperare la linea
recover_direction = None      # "SX" o "DX"
RECOVER_MAX_MS = 5000         # timeout massimo sicurezza (5 secondi)
recover_start_ms = 0          # quando è iniziato il recupero

# ============================
# STATO MANOVRA OSTACOLO (2 FASI)
# ============================

ostacolo_fase = 0          # 0=nessuno, 1=allontana (cieco 2s), 2=circumnaviga cercando linea
ostacolo_fase1_end = 0     # timestamp ms fine fase 1

# ============================
# CICLO PRINCIPALE
# ============================

while True:
    time.sleep(0.05)
    now_ms = int(time.time() * 1000)

    frame = picam2.capture_array("main")
    if frame is None:
        continue

    send_line = "STOP\n"
    command = "STOP"
    mode = "IDLE"

    # ============================
    # LEGGI MESSAGGI IN ARRIVO DA ARDUINO
    # ============================

    while ser.in_waiting > 0:
        msg = ser.readline().decode(errors='ignore').strip()
        if msg == "OSTACOLO" and ostacolo_fase == 0:
            ostacolo_fase = 1
            ostacolo_fase1_end = now_ms + 2000   # fase 1 dura 2 secondi
            ser.reset_input_buffer()             # svuota messaggi OSTACOLO duplicati
            print(">>> OSTACOLO RILEVATO → Fase 1: allontanamento a destra")
            break

    # ============================
    # MANOVRA OSTACOLO - FASE 1
    # Gira a destra per 2 secondi, cieco (ignora camera)
    # ============================

    if ostacolo_fase == 1:
        send_line = "CURVA_OSTACOLO_DX\n"
        command = "CURVA_OSTACOLO_DX"
        mode = "OSTACOLO_FASE1: allontanamento"

        if now_ms >= ostacolo_fase1_end:
            ostacolo_fase = 2
            print(">>> OSTACOLO Fase 2: circumnavigazione + ricerca linea")

        if send_line != last_command:
            ser.write(send_line.encode())
            last_command = send_line
        print("Comando inviato:", send_line.strip(), "| Modo:", mode)
        continue

    # ============================
    # MANOVRA OSTACOLO - FASE 2
    # Continua a girare a destra ma controlla la camera:
    # appena trova la linea, va a destra e torna al line following
    # ============================

    elif ostacolo_fase == 2:
        gray_obs = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        _, thresh_obs = cv2.threshold(gray_obs, threshold, 255, cv2.THRESH_BINARY_INV)

        area_nord_obs = thresh_obs[0:row_h, center_start:center_end]
        val_nord_obs = get_area(area_nord_obs)

        if val_nord_obs > area_threshold:
            # Linea trovata → vai a destra e riprendi normale
            ostacolo_fase = 0
            ser.write(b"OSTACOLO_FINE\n")   # segnala ad Arduino fine manovra
            send_line = "DESTRA\n"
            command = "DESTRA"
            mode = "OSTACOLO_FINE: linea ritrovata → DESTRA"
            print(">>> LINEA RITROVATA → ripresa line following")
        else:
            # Continua a circumnavigare
            send_line = "CURVA_OSTACOLO_DX\n"
            command = "CURVA_OSTACOLO_DX"
            mode = "OSTACOLO_FASE2: circumnavigazione"

        if send_line != last_command:
            ser.write(send_line.encode())
            last_command = send_line
        print("Comando inviato:", send_line.strip(), "| Modo:", mode)
        continue

    # ============================
    # MODALITÀ SILENZIOSA (1.5s dopo green)
    # ============================

    in_green_silence = now_ms < green_silence_until

    # ============================
    # RECUPERO CURVA STRETTA (gira finché vede nero)
    # ============================
    if in_recover_state:
        # Calcola thresh per vedere se la linea è tornata
        gray_rec = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        _, thresh_rec = cv2.threshold(gray_rec, threshold, 255, cv2.THRESH_BINARY_INV)
        area_nord_rec = thresh_rec[0:row_h, center_start:center_end]
        val_nord_rec = get_area(area_nord_rec)

        timeout_rec = (now_ms - recover_start_ms) > RECOVER_MAX_MS

        if val_nord_rec > area_threshold or timeout_rec:
            # Linea trovata o timeout → esci dal recupero e segui la linea
            in_recover_state = False
            recover_direction = None
            mode = "RECOVER_DONE: linea ritrovata" if not timeout_rec else "RECOVER_TIMEOUT"
            send_line = "AVANTI\n"
            command = "AVANTI"
        else:
            # Continua a girare nella direzione memorizzata
            if recover_direction == "SX":
                send_line = "CURVA_STRETTA_SX\n"
                command = "CURVA_STRETTA_SX"
            else:
                send_line = "CURVA_STRETTA_DX\n"
                command = "CURVA_STRETTA_DX"
            mode = f"RECOVERING {'SX' if recover_direction == 'SX' else 'DX'} ({now_ms - recover_start_ms}ms)"

        if send_line != last_command:
            ser.write(send_line.encode())
            last_command = send_line
        print("Comando inviato:", send_line.strip(), "| Modo:", mode)
        # Salta il resto ma aggiorna HUD
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        area_nord = thresh[0:row_h, center_start:center_end]

    elif in_green_silence:
        send_line = last_command or "STOP\n"
        mode = "GREEN_SILENCE"

    else:
        # --- LINEA NERA ---
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

        # --- HSV ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

        # ============================
        # RILEVAMENTO ROSSO E ARGENTO (STOP IMMEDIATO)
        # ============================

        lower_red1 = np.array([0, 80, 80])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 80, 80])
        upper_red2 = np.array([180, 255, 255])

        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        lower_silver = np.array([0, 0, 200])
        upper_silver = np.array([180, 40, 255])
        mask_silver = cv2.inRange(hsv, lower_silver, upper_silver)

        mask_danger = cv2.bitwise_or(mask_red, mask_silver)
        danger_area = cv2.countNonZero(mask_danger)

        # ROI danger: solo la fascia centrale orizzontale davanti al robot
        danger_roi_y_start = int(height * 0.2)
        danger_roi_y_end   = int(height * 0.7)
        mask_danger_roi = mask_danger[danger_roi_y_start:danger_roi_y_end, center_start:center_end]
        danger_area_roi = cv2.countNonZero(mask_danger_roi)

        if danger_area_roi > 400 and not in_green_silence and not in_recover_state:
            send_line = "STOP\n"
            command = "STOP"
            mode = "DANGER_COLOR_DETECTED"

            val_nord_tmp = get_area(thresh[0:row_h, center_start:center_end])
            if val_nord_tmp < area_threshold:
                ser.write(send_line.encode())
                last_command = send_line
                print("Comando inviato:", send_line.strip(), "| Modo:", mode)
                continue

        # ============================
        # MARKER VERDI
        # ============================

        lower_green = np.array([40, 60, 40])
        upper_green = np.array([85, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)

        # Strip centrale
        strip_height = 30
        strip = thresh[
            height // 2 - strip_height // 2 : height // 2 + strip_height // 2,
            :
        ]

        M = cv2.moments(strip)
        cx_strip = int(M["m10"] / M["m00"]) if M["m00"] != 0 else width_center

        smoothed_cx_strip = int(
            smoothing_alpha * cx_strip +
            (1 - smoothing_alpha) * smoothed_cx_strip
        )

        # ROI line-following
        area_sx = thresh[:, 0:center_start]
        area_dx = thresh[:, center_end:width]
        area_nord = thresh[0:row_h, center_start:center_end]

        # ROI SUD (per zig-zag)
        area_sud_sx     = thresh[row_h_sud:height, 0:center_start]
        area_sud_dx     = thresh[row_h_sud:height, center_end:width]
        area_sud_centro = thresh[row_h_sud:height, center_start:center_end]

        val_nord     = get_area(area_nord)
        val_sx       = get_area(area_sx)
        val_dx       = get_area(area_dx)
        val_sud_sx   = get_area(area_sud_sx)
        val_sud_dx   = get_area(area_sud_dx)
        val_sud_centro = get_area(area_sud_centro)

        # ============================
        # RICONOSCIMENTO MARKER VERDI (contorni)
        # ============================

        green_contours, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        green_markers = 0

        for cnt in green_contours:
            area = cv2.contourArea(cnt)
            if area < MIN_GREEN_AREA or area > MAX_GREEN_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if not (GREEN_Y_MIN <= y <= GREEN_Y_MAX):
                continue

            if abs(w - h) > 20:
                continue

            green_markers += 1
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # ============================
        # ROI STATICHE PER DIREZIONE GREEN
        # ============================

        roi_green_sx = mask_green[
            GREEN_ROI_Y : GREEN_ROI_Y + GREEN_ROI_H,
            GREEN_SX_X : GREEN_SX_X + GREEN_ROI_W
        ]

        roi_green_dx = mask_green[
            GREEN_ROI_Y : GREEN_ROI_Y + GREEN_ROI_H,
            GREEN_DX_X : GREEN_DX_X + GREEN_ROI_W
        ]

        area_green_sx = cv2.countNonZero(roi_green_sx)
        area_green_dx = cv2.countNonZero(roi_green_dx)

        # ============================
        # PRIORITÀ MARKER VERDI
        # ============================

        if area_green_sx > GREEN_STATIC_THRESHOLD and area_green_dx < GREEN_STATIC_THRESHOLD:

            ser.write(b"AVANTI\n")
            time.sleep(1.5)

            send_line = "GREEN_DX\n"
            _last_special = "GREEN_DX"
            _last_send_time = now_ms
            green_silence_until = now_ms + 1500
            command = "GREEN_DX"
            mode = "GREEN_MARKER_SX"

        elif area_green_dx > GREEN_STATIC_THRESHOLD and area_green_sx < GREEN_STATIC_THRESHOLD:

            ser.write(b"AVANTI\n")
            time.sleep(1.5)

            send_line = "GREEN_SX\n"
            _last_special = "GREEN_SX"
            _last_send_time = now_ms
            green_silence_until = now_ms + 1500
            command = "GREEN_SX"
            mode = "GREEN_MARKER_DX"

        else:
            _last_special = None

            # ============================
            # DEAD-END RCJ
            # ============================

            if double_nord_rotate:
                double_nord_frames += 1
                send_line = CMD_CURVA_DX
                command = "ROTATE_DOUBLE_NORD"
                mode = f"DOUBLE_NORD_ROTATE ({double_nord_frames})"

                if (double_nord_frames >= double_nord_min_frames and
                    val_nord > area_threshold and
                    green_markers < 2):

                    double_nord_rotate = False
                    double_nord_frames = 0
                    send_line = "AVANTI\n"
                    command = "AVANTI"
                    mode = "DOUBLE_NORD_DONE"

                if double_nord_frames >= double_nord_max_frames:
                    double_nord_rotate = False
                    double_nord_frames = 0
                    send_line = "AVANTI\n"
                    command = "AVANTI"
                    mode = "DOUBLE_NORD_TIMEOUT"

            elif green_markers >= 2 and not in_rotate_state:
                double_nord_rotate = True
                double_nord_frames = 0
                send_line = "STOP\n"
                command = "ENTER_DOUBLE_NORD_ROTATE"
                mode = "ENTER_DOUBLE_NORD_ROTATE"

            # ============================
            # ROTAZIONE NORMALE
            # ============================

            elif in_rotate_state:
                rotate_frames_sent += 1

                if rotate_direction == "SX":
                    send_line = CMD_CURVA_SX
                    command = "CURVA_STRETTA_SX"
                else:
                    send_line = CMD_CURVA_DX
                    command = "CURVA_STRETTA_DX"

                mode = "ROTATING_IN_PLACE"

                if val_nord > area_threshold:
                    cx_local = get_centroid_x(area_nord)
                    if cx_local is not None:
                        local_center = (center_end - center_start) // 2
                        error = cx_local - local_center

                        if abs(error) < centroid_deadzone and rotate_frames_sent >= rotate_min_frames:
                            in_rotate_state = False
                            rotate_direction = None
                            rotate_frames_sent = 0
                            post_rotate_remaining = post_rotate_hold
                            send_line = "AVANTI\n"
                            command = "AVANTI"
                            mode = "ROTATE_DONE -> AVANTI"

                if rotate_frames_sent >= rotate_max_frames:
                    in_rotate_state = False
                    rotate_direction = None
                    rotate_frames_sent = 0
                    post_rotate_remaining = post_rotate_hold
                    send_line = "AVANTI\n"
                    command = "AVANTI"
                    mode = "ROTATE_TIMEOUT -> AVANTI"

            # ============================
            # LINE FOLLOWING NORMALE
            # ============================

            else:
                if val_nord > area_threshold:
                    cx_local = get_centroid_x(area_nord)
                    if cx_local is None:
                        cx_local = smoothed_cx_strip - center_start

                    local_center = (center_end - center_start) // 2
                    error = cx_local - local_center

                    # Aggiorna storia centroidi con peso esponenziale
                    # I frame più recenti pesano di più (peso = indice+1)
                    cx_abs = center_start + cx_local
                    centroid_history.append(cx_abs)
                    if len(centroid_history) > CENTROID_HISTORY_LEN:
                        centroid_history.pop(0)

                    # MIGLIORAMENTO 1: reset memoria se la linea torna dopo essere stata persa
                    if frames_lost_count >= FRAMES_LOST_THRESHOLD:
                        centroid_history.clear()
                        last_centroid_direction = None
                        last_centroid_speed = 0

                    # Reset frames_lost: la linea è visibile
                    frames_lost_count = 0

                    # Calcola velocità con media pesata esponenziale sugli spostamenti
                    if len(centroid_history) >= 2:
                        deltas = [centroid_history[i+1] - centroid_history[i]
                                  for i in range(len(centroid_history)-1)]
                        # Pesi crescenti: frame più recente pesa di più
                        weights = list(range(1, len(deltas) + 1))
                        weighted_speed = sum(d * w for d, w in zip(deltas, weights))
                        total_weight = sum(weights)
                        last_centroid_speed = weighted_speed / total_weight

                        if last_centroid_speed < -0.5:
                            last_centroid_direction = "SX"
                        elif last_centroid_speed > 0.5:
                            last_centroid_direction = "DX"
                        else:
                            # Velocità quasi zero: usa posizione assoluta come backup
                            if error < 0:
                                last_centroid_direction = "SX"
                            elif error > 0:
                                last_centroid_direction = "DX"
                    else:
                        # History corta: usa direttamente posizione
                        if error < 0:
                            last_centroid_direction = "SX"
                        elif error > 0:
                            last_centroid_direction = "DX"

                    # Correzione proporzionale all'errore (3 livelli)
                    if abs(error) < centroid_deadzone:
                        send_line = "AVANTI\n"
                        command = "AVANTI"
                        mode = "NORD: LINEA DRITTA"

                    elif abs(error) < 80:
                        # Curva larga
                        if error < 0:
                            send_line = "DESTRA\n"
                            command = "DESTRA"
                            mode = "NORD: CURVA LARGA DX"
                        else:
                            send_line = "SINISTRA\n"
                            command = "SINISTRA"
                            mode = "NORD: CURVA LARGA SX"

                    else:
                        # Curva stretta
                        if error < 0:
                            send_line = "CURVA_STRETTA_DX\n"
                            command = "CURVA_STRETTA_DX"
                            mode = "NORD: CURVA STRETTA DX"
                        else:
                            send_line = "CURVA_STRETTA_SX\n"
                            command = "CURVA_STRETTA_SX"
                            mode = "NORD: CURVA STRETTA SX"

                else:
                    # Incrementa contatore frame senza linea
                    frames_lost_count += 1

                    # Linea non in NORD → PRIMA PRIORITÀ: ultima direzione centroide
                    # MIGLIORAMENTO 2: attiva GREEN solo dopo FRAMES_LOST_THRESHOLD frame consecutivi
                    if (last_centroid_direction is not None
                            and frames_lost_count >= FRAMES_LOST_THRESHOLD
                            and val_sx <= area_threshold
                            and val_dx <= area_threshold
                            and val_sud_sx <= area_threshold
                            and val_sud_dx <= area_threshold
                            and val_sud_centro <= area_threshold):

                        # Avvia recupero curva stretta: gira finché non vede la linea
                        speed_abs = abs(last_centroid_speed)
                        in_recover_state = True
                        recover_start_ms = now_ms
                        if last_centroid_direction == "SX":
                            recover_direction = "SX"
                            send_line = "CURVA_STRETTA_SX\n"
                            command = "CURVA_STRETTA_SX"
                            mode = f"PERSA [{frames_lost_count}f, spd {last_centroid_speed:.1f}] → RECOVER SX"
                        else:
                            recover_direction = "DX"
                            send_line = "CURVA_STRETTA_DX\n"
                            command = "CURVA_STRETTA_DX"
                            mode = f"PERSA [{frames_lost_count}f, spd {last_centroid_speed:.1f}] → RECOVER DX"



                    elif val_sx > area_threshold and val_dx <= area_threshold:
                        in_rotate_state = True
                        rotate_direction = "SX"
                        rotate_frames_sent = 0
                        send_line = "STOP\n"
                        command = "ENTER_ROTATE_SX"
                        mode = "ENTER_ROTATE_SX"

                    elif val_dx > area_threshold and val_sx <= area_threshold:
                        in_rotate_state = True
                        rotate_direction = "DX"
                        rotate_frames_sent = 0
                        send_line = "STOP\n"
                        command = "ENTER_ROTATE_DX"
                        mode = "ENTER_ROTATE_DX"

                    elif val_sx > area_threshold and val_dx > area_threshold:
                        if smoothed_cx_strip < width_center:
                            send_line = "DESTRA\n"
                            command = "DESTRA"
                            mode = "ENTRAMBI LATI -> CORREZIONE SX"
                        else:
                            send_line = "SINISTRA\n"
                            command = "SINISTRA"
                            mode = "ENTRAMBI LATI -> CORREZIONE DX"

                    # ============================
                    # RICERCA ZIG-ZAG (ROI SUD)
                    # La linea è in basso nel frame (curva a zig-zag)
                    # ============================

                    elif val_sud_sx > area_threshold and val_sud_dx <= area_threshold:
                        send_line = "SINISTRA\n"
                        command = "SINISTRA"
                        mode = "ZIG-ZAG: linea in basso SX"

                    elif val_sud_dx > area_threshold and val_sud_sx <= area_threshold:
                        send_line = "DESTRA\n"
                        command = "DESTRA"
                        mode = "ZIG-ZAG: linea in basso DX"

                    elif val_sud_centro > area_threshold:
                        send_line = "AVANTI\n"
                        command = "AVANTI"
                        mode = "ZIG-ZAG: linea in basso CENTRO"

                    # Fallback: usa l'ultima direzione del centroide noto (pallino rosso)
                    # Se il pallino stava andando a SX prima di perdere la linea → gira SX
                    # Se il pallino stava andando a DX prima di perdere la linea → gira DX
                    else:
                        if last_centroid_direction == "SX":
                            send_line = "SINISTRA\n"
                            command = "SINISTRA"
                            mode = "RICERCA: ultimo centroide → SX"

                        elif last_centroid_direction == "DX":
                            send_line = "DESTRA\n"
                            command = "DESTRA"
                            mode = "RICERCA: ultimo centroide → DX"

                        # Nessuna memoria → usa smoothed_cx_strip
                        elif smoothed_cx_strip < col_width:
                            send_line = "DESTRA\n"
                            command = "DESTRA"
                            mode = "RICERCA: strip → DESTRA"

                        elif smoothed_cx_strip < 2 * col_width:
                            send_line = "AVANTI\n"
                            command = "AVANTI"
                            mode = "RICERCA: strip → AVANTI"

                        else:
                            send_line = "SINISTRA\n"
                            command = "SINISTRA"
                            mode = "RICERCA: strip → SINISTRA"

    # ============================
    # POST ROTATE HOLD
    # ============================

    if post_rotate_remaining > 0 and not in_rotate_state and not double_nord_rotate and now_ms >= green_silence_until and not in_recover_state:
        post_rotate_remaining -= 1
        send_line = "AVANTI\n"
        command = "AVANTI"
        mode = "POST_ROTATE_HOLD"

    # ============================
    # INVIO SERIALE
    # ============================

    if send_line != last_command:
        ser.write(send_line.encode())
        last_command = send_line
        print("Comando inviato:", send_line.strip(), "| Modo:", mode)
    else:
        print("Comando ignorato:", send_line.strip(), "| Modo:", mode)

    # ============================
    # HUD GRAFICO COMPLETO
    # ============================

    # ROI SX
    cv2.rectangle(frame, (0, 0), (center_start, height), (255, 0, 0), 2)
    # ROI DX
    cv2.rectangle(frame, (center_end, 0), (width, height), (255, 0, 0), 2)
    # ROI NORD
    cv2.rectangle(frame, (center_start, 0), (center_end, row_h), (0, 255, 255), 2)
    # ROI SUD SX
    cv2.rectangle(frame, (0, row_h_sud), (center_start, height), (255, 100, 0), 2)
    # ROI SUD DX
    cv2.rectangle(frame, (center_end, row_h_sud), (width, height), (255, 100, 0), 2)
    # ROI SUD CENTRO
    cv2.rectangle(frame, (center_start, row_h_sud), (center_end, height), (100, 255, 100), 2)

    # Strip centrale
    cv2.rectangle(frame,
                  (0, height // 2 - strip_height // 2),
                  (width, height // 2 + strip_height // 2),
                  (0, 128, 255), 1)

    # Centroid strip
    cv2.circle(frame, (int(smoothed_cx_strip), height // 2), 6, (0, 0, 255), -1)

    # Centroid nord
    cx_local = get_centroid_x(area_nord)
    if cx_local is not None:
        cx_global = center_start + cx_local
        cv2.circle(frame, (cx_global, row_h // 2), 6, (0, 255, 0), -1)

    # Linea centrale
    cv2.line(frame, (width_center, 0), (width_center, height), (200, 200, 200), 1)

    # ROI verdi SX/DX
    cv2.rectangle(frame,
                  (GREEN_SX_X, GREEN_ROI_Y),
                  (GREEN_SX_X + GREEN_ROI_W, GREEN_ROI_Y + GREEN_ROI_H),
                  (0, 255, 0), 2)
    cv2.rectangle(frame,
                  (GREEN_DX_X, GREEN_ROI_Y),
                  (GREEN_DX_X + GREEN_ROI_W, GREEN_ROI_Y + GREEN_ROI_H),
                  (0, 255, 0), 2)

    # Testo stato
    cv2.putText(frame, f"CMD: {command}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"MODE: {mode}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Stato ostacolo
    if ostacolo_fase > 0:
        cv2.putText(frame, f"OSTACOLO FASE {ostacolo_fase}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Line Follower - RCJ", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        ser.write("STOP\n".encode())
        break

cv2.destroyAllWindows()
