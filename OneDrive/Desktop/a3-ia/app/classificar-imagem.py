import cv2
import joblib

from backend.features import extrair_features

modelo = joblib.load("modelo/knn_model.pkl")

url = "http://192.168.0.100/capture"

cap = cv2.VideoCapture(url)

while True:

    ret, frame = cap.read()

    if not ret:
        continue

    features = extrair_features(frame)

    classe = modelo.predict([features])[0]

    cv2.putText(
        frame,
        classe,
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("CLASSIFICADOR", frame)

    tecla = cv2.waitKey(1)

    if tecla == 27:
        break

cap.release()
cv2.destroyAllWindows()