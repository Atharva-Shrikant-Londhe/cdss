# ============================================
# FILE: embeddings/medical_embedder.py
# ============================================
"""
Medical embedding generation
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Any
import warnings

class MedicalEmbedder:
    """Creates embeddings using MedEmbed model with fallback"""
    
    def __init__(self, model_name: str = "abhinand/MedEmbed-base-v0.1"):
        print(f"Loading embedding model: {model_name}")
        self.model = None
        self.model_name = model_name
        
        # Try loading MedEmbed first
        if not self._try_load_medembed(model_name):
            # Fallback to reliable general model
            self._load_fallback_model()
        
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"âœ“ Embedding dimension: {self.dimension}")
    
    def _try_load_medembed(self, model_name: str) -> bool:
        """Try to load MedEmbed model with various strategies"""
        
        # Strategy 1: Try with trust_remote_code
        try:
            print(f"  Attempting strategy 1: trust_remote_code...")
            self.model = SentenceTransformer(
                model_name,
                trust_remote_code=True
            )
            print(f"âœ“ Successfully loaded {model_name}")
            return True
        except Exception as e1:
            print(f"  Strategy 1 failed")
        
        # Strategy 2: Try basic load
        try:
            print(f"  Attempting strategy 2: basic load...")
            self.model = SentenceTransformer(model_name)
            print(f"âœ“ Successfully loaded {model_name}")
            return True
        except Exception as e2:
            print(f"  Strategy 2 failed")
        
        # Strategy 3: Try with explicit cache
        try:
            print(f"  Attempting strategy 3: explicit cache...")
            import os
            cache_folder = os.path.expanduser("~/.cache/torch/sentence_transformers")
            self.model = SentenceTransformer(
                model_name,
                cache_folder=cache_folder
            )
            print(f"âœ“ Successfully loaded {model_name}")
            return True
        except Exception as e3:
            print(f"  Strategy 3 failed")
        
        print(f"âœ— All strategies failed for {model_name}")
        return False
    
    def _load_fallback_model(self):
        """Load fallback embedding model"""
        print("\n" + "="*60)
        print("âš ï¸  MedEmbed model could not be loaded")
        print("Falling back to 'sentence-transformers/all-MiniLM-L6-v2'")
        print("This is a general-purpose model (not medical-specific)")
        print("="*60 + "\n")
        
        try:
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            print("âœ“ Fallback model loaded successfully")
        except Exception as e:
            print(f"Fallback model failed: {e}")
            print("Trying alternative fallback: 'all-mpnet-base-v2'")
            try:
                self.model = SentenceTransformer('all-mpnet-base-v2')
                print("âœ“ Alternative fallback loaded successfully")
            except Exception as e2:
                raise RuntimeError(f"All embedding models failed to load: {e2}")
    
    def create_embeddings(self, chunks: List) -> np.ndarray:
        """Create embeddings for all chunks"""
        texts = [chunk.text for chunk in chunks]
        
        print(f"   🔮 Creating embeddings for {len(texts)} chunks using {self.model_name}...")
        
        try:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True,
                batch_size=32
            )
            print(f"   ✅ Embeddings created: shape {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            print(f"Error during encoding: {e}")
            print("Attempting batch encoding with smaller batch size...")
            
            # Fallback: encode in smaller batches
            embeddings_list = []
            batch_size = 8
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                batch_embeddings = self.model.encode(
                    batch,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                embeddings_list.append(batch_embeddings)
                print(f"Processed {min(i+batch_size, len(texts))}/{len(texts)} chunks")
            
            return np.vstack(embeddings_list)
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query"""
        try:
            # Validate input
            if query is None:
                raise ValueError("Query cannot be None")
            
            if not isinstance(query, str):
                query = str(query)
            
            if len(query.strip()) == 0:
                raise ValueError("Query cannot be empty")
            
            # Encode the query
            print(f"ðŸ” Encoding query (length: {len(query)} chars)...")
            embedding = self.model.encode([query], convert_to_numpy=True)
            print(f"âœ… Query encoded successfully. Shape: {embedding.shape}")
            
            return embedding
            
        except Exception as e:
            print(f"âŒ Error encoding query: {e}")
            print(f"Query type: {type(query)}")
            print(f"Query value: {query if query is not None else 'None'}")
            import traceback
            traceback.print_exc()
            raise