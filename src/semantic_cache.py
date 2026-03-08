from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, similarity_threshold=0.75):

        self.cache = []

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.threshold = similarity_threshold

        self.hit_count = 0
        self.miss_count = 0


    def search(self, query):

        query_embedding = self.model.encode(query)

        for item in self.cache:

            score = cosine_similarity(
                [query_embedding],
                [item["embedding"]]
            )[0][0]

            if score >= self.threshold:

                self.hit_count += 1

                return True, item, score

        self.miss_count += 1

        return False, None, None


    def add(self, query, result, cluster):

        embedding = self.model.encode(query)

        self.cache.append({
            "query": query,
            "result": result,
            "cluster": cluster,
            "embedding": embedding
        })


    def stats(self):

        total = len(self.cache)

        total_requests = self.hit_count + self.miss_count

        hit_rate = 0

        if total_requests > 0:
            hit_rate = self.hit_count / total_requests

        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }


    def clear(self):

        self.cache = []

        self.hit_count = 0
        self.miss_count = 0