from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.http import models

class SemanticCache:
    def __init__(self):
        # Connect directly to the Qdrant Docker container running on port 6333
        self.client = QdrantClient(url="http://localhost:6333")
        self.collection_name = "orchestrator_cache"
        self.vector_size = 384  # Exact output dimension size of our all-MiniLM-L6-v2 model

        # Boot up the database collection if it doesn't exist yet
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size, 
                    distance=models.Distance.COSINE # The mathematical angle between vectors
                )
            )

    def search_cache(self, query_embedding: list[float], threshold: float = 0.90):
        """
        Searches the cache for a highly similar past prompt using Qdrant's Query API.
        """
        # Updated to use the unified query_points interface
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=1,
            score_threshold=threshold 
        ).points
        
        if search_result:
            return search_result[0].payload
        return None

    def store_in_cache(self, prompt: str, embedding: list[float], response: str, category: str):
        """Saves a successfully generated AI response into the vector database."""
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid4()), 
                    vector=embedding,
                    payload={
                        "prompt": prompt,
                        "response": response,
                        "category": category
                    }
                )
            ]
        )

# Initialize it as a singleton
vector_cache = SemanticCache()