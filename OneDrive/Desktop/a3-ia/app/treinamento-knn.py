import os
import cv2
import joblib

from sklearn.neighbors import KNeighborsClassifier

from backend.features import extrair_features

X = []
y = []

dataset = "dataset"

for classe in os.listdir(dataset):

    pasta = os.path.join(dataset, classe)

    for arquivo in os.listdir(pasta):

        caminho = os.path.join(pasta, arquivo)

        img = cv2.imread(caminho)

        if img is None:
            continue

        features = extrair_features(img)

        X.append(features)

        y.append(classe)

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X, y)

os.makedirs("modelo", exist_ok=True)

joblib.dump(knn, "modelo/knn_model.pkl")

print("Modelo treinado com sucesso")