import chromadb
from sentence_transformers import SentenceTransformer
import joblib
import numpy as np

DB_PATH = "database"
MODEL_PATH = "cluster_model.pkl"


class SearchEngine:

    def __init__(self):

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        client = chromadb.PersistentClient(path=DB_PATH)

        self.collection = client.get_collection("news_collection")

        # load clustering model
        self.cluster_model = joblib.load(MODEL_PATH)


    def search(self, query):

        embedding = self.model.encode(query)

        # vector search
        results = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=3
        )

        # compute cluster probabilities
        probs = self.cluster_model.predict_proba([embedding])[0]

        dominant_cluster = int(np.argmax(probs))

        return results["documents"][0], dominant_cluster