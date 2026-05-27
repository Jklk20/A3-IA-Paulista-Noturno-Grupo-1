from flask import Flask, jsonify
import cv2
import joblib

from backend.features import extrair_features

app = Flask(__name__)

modelo = joblib.load("modelo/knn_model.pkl")

URL_CAMERA = "http://192.168.0.100/capture"

@app.route("/classificar")

def classificar():

    cap = cv2.VideoCapture(URL_CAMERA)

    ret, frame = cap.read()

    cap.release()

    if not ret:

        return jsonify({

            "erro": "falha_camera"

        })

    features = extrair_features(frame)

    classe = modelo.predict([features])[0]

    return jsonify({

        "classe": classe

    })

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",
        port=5000,
        debug=True
    )