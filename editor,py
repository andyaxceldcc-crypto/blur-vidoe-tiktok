import cv2
import mediapipe as mp
import numpy as np

video_path = r"C:\Users\user\Desktop\edicion real\andy.mp4"

cap = cv2.VideoCapture(video_path)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_pro_max.mp4', fourcc, fps, (width, height))

mp_selfie = mp.solutions.selfie_segmentation
segment = mp_selfie.SelfieSegmentation(model_selection=1)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    print("Frame:", frame_count)

    # convertir a RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = segment.process(rgb)

    mask = result.segmentation_mask

    # 🔥 SUAVIZAR máscara (clave)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)

    # 🔥 EXPANDIR zona persona (quita bordes feos)
    kernel = np.ones((7,7), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # limitar valores
    mask = np.clip(mask, 0, 1)

    # convertir a 3 canales
    mask_3d = np.stack((mask,)*3, axis=-1)

    # 🔥 BLUR EXTREMO fondo
    blurred = cv2.GaussianBlur(frame, (121, 121), 0)

    # 🔥 MEZCLA SUAVE (sin bordes duros)
    output = frame * mask_3d + blurred * (1 - mask_3d)
    output = output.astype(np.uint8)

    # 🔥 MEJORA NITIDEZ (cara/persona)
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5,-1],
                               [0, -1, 0]])

    sharp = cv2.filter2D(output, -1, sharpen_kernel)

    # aplicar nitidez solo a persona
    output = sharp * mask_3d + output * (1 - mask_3d)
    output = output.astype(np.uint8)

    # preview opcional
    cv2.imshow("preview", output)
    if cv2.waitKey(1) & 0xFF == 27:
        break

    out.write(output)

cap.release()
out.release()
cv2.destroyAllWindows()
