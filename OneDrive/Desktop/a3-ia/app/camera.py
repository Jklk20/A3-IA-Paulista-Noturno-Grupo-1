import cv2

url = "http://192.168.0.100/capture"

cap = cv2.VideoCapture(url)

while True:

    ret, frame = cap.read()

    if ret:

        cv2.imshow("ESP32-CAM", frame)

    tecla = cv2.waitKey(1)

    if tecla == 27:
        break

cap.release()
cv2.destroyAllWindows()