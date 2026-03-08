import numpy as np
import chromadb
from sklearn.mixture import GaussianMixture
import joblib

DB_PATH = "database"
MODEL_PATH = "cluster_model.pkl"


def train_clustering_model(n_clusters=15):

    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_collection("news_collection")

    data = collection.get(include=["embeddings"])

    embeddings = np.array(data["embeddings"])

    print("Training clustering model...")

    gmm = GaussianMixture(
        n_components=n_clusters,
        random_state=42
    )

    gmm.fit(embeddings)

    joblib.dump(gmm, MODEL_PATH)

    print("Clustering model saved.")