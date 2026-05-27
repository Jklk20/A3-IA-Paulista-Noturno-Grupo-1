import cv2
import numpy as np

def extrair_features(img):

    img = cv2.resize(img, (200, 200))

    media_b = np.mean(img[:,:,0])
    media_g = np.mean(img[:,:,1])
    media_r = np.mean(img[:,:,2])

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5,5), 0)

    _, thresh = cv2.threshold(
        blur,
        80,
        255,
        cv2.THRESH_BINARY_INV
    )

    contornos, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    area = 0
    largura = 0
    altura = 0
    perimetro = 0

    if contornos:

        maior = max(contornos, key=cv2.contourArea)

        area = cv2.contourArea(maior)

        perimetro = cv2.arcLength(maior, True)

        x,y,w,h = cv2.boundingRect(maior)

        largura = w
        altura = h

    return [

        media_r,
        media_g,
        media_b,

        largura,
        altura,

        area,

        perimetro
    ]