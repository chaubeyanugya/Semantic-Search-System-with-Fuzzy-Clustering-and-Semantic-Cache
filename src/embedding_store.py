import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from src.data_loader import load_dataset

DB_PATH = "database"


def build_vector_database():

    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_or_create_collection("news_collection")

    # check if embeddings already exist
    existing = collection.count()

    if existing > 0:
        print(f"Database already contains {existing} embeddings. Skipping rebuild.")
        return

    print("Building vector database...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    documents = load_dataset()

    for i, doc in enumerate(tqdm(documents)):

        embedding = model.encode(doc)

        collection.add(
            documents=[doc],
            embeddings=[embedding.tolist()],
            ids=[str(i)]
        )

    print("Vector database created successfully.")