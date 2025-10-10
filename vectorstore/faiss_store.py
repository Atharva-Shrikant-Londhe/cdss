"""
FAISS vector store management
"""

import faiss
import numpy as np
import json
from typing import List, Tuple

class FAISSVectorStore:
    """Manages FAISS vector store"""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks = []
    
    def add_chunks(self, chunks: List, embeddings: np.ndarray):
        """Add chunks and embeddings to the store"""
        self.index.add(embeddings.astype('float32'))
        self.chunks.extend(chunks)
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple]:
        """Search for similar chunks"""
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        return results
    
    def save(self, path: str):
        """Save vector store to disk"""
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}_chunks.json", 'w') as f:
            chunks_data = [
                {
                    'text': c.text,
                    'entities': c.entities,
                    'chunk_id': c.chunk_id,
                    'source_page': c.source_page,
                    'chunk_type': c.chunk_type
                }
                for c in self.chunks
            ]
            json.dump(chunks_data, f)
    
    def load(self, path: str):
        """Load vector store from disk"""
        from models.data_models import Chunk
        
        self.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}_chunks.json", 'r') as f:
            chunks_data = json.load(f)
            self.chunks = [
                Chunk(
                    text=c['text'],
                    entities=c['entities'],
                    chunk_id=c['chunk_id'],
                    source_page=c['source_page'],
                    chunk_type=c['chunk_type']
                )
                for c in chunks_data
            ]
