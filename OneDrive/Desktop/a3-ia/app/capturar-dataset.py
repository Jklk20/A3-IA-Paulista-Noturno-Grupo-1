import cv2
import os

url = "http://192.168.0.100/capture"

classe = "cubo_vermelho"

pasta = f"dataset/{classe}"

os.makedirs(pasta, exist_ok=True)

contador = len(os.listdir(pasta))

cap = cv2.VideoCapture(url)

while True:

    ret, frame = cap.read()

    if ret:

        cv2.imshow("CAPTURA", frame)

    tecla = cv2.waitKey(1)

    if tecla == ord('s'):

        caminho = f"{pasta}/{contador}.jpg"

        cv2.imwrite(caminho, frame)

        print("Imagem salva:", caminho)

        contador += 1

    elif tecla == 27:
        break

cap.release()
cv2.destroyAllWindows()