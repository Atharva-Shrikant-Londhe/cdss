"""
Hybrid Search Implementation for Medical CDSS
Combines Dense (Semantic) + Sparse (BM25) Search
"""

import numpy as np
from typing import List, Dict, Tuple, Any
from rank_bm25 import BM25Okapi
import faiss

class HybridSearchVectorStore:
    """
    Advanced vector store with hybrid search capabilities
    Combines:
    1. Dense vectors (FAISS) for semantic similarity
    2. Sparse vectors (BM25) for keyword matching
    3. Entity-based boosting
    """
    
    def __init__(self, dimension: int):
        # Dense vector index (FAISS)
        self.dense_index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine
        
        # Sparse search (BM25)
        self.bm25 = None
        self.tokenized_corpus = []
        
        # Storage
        self.chunks = []
        self.dimension = dimension
        
        # Weights for hybrid scoring
        self.dense_weight = 0.7  # 70% semantic
        self.sparse_weight = 0.3  # 30% keyword
        self.entity_boost = 0.2   # 20% bonus for entity matches
    
    def add_chunks(self, chunks: List, embeddings: np.ndarray):
        """Add chunks with both dense and sparse indexing"""
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to dense index
        self.dense_index.add(embeddings)
        
        # Add to sparse index (BM25)
        for chunk in chunks:
            # Tokenize chunk text
            tokens = self._tokenize(chunk.text)
            self.tokenized_corpus.append(tokens)
        
        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        # Store chunks
        self.chunks.extend(chunks)
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization (can be enhanced with medical tokenizer)"""
        import re
        # Convert to lowercase and split on non-alphanumeric
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def hybrid_search(
        self, 
        query_embedding: np.ndarray, 
        query_text: str,
        query_entities: List[str],
        k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Hybrid search combining dense, sparse, and entity matching
        
        Args:
            query_embedding: Dense vector from embedding model
            query_text: Raw query text for BM25
            query_entities: Extracted entities from query
            k: Number of results to return
        
        Returns:
            List of (chunk, hybrid_score) tuples
        """
        # 1. Dense search (semantic similarity)
        dense_scores = self._dense_search(query_embedding, k * 3)  # Get more candidates
        
        # 2. Sparse search (keyword matching)
        sparse_scores = self._sparse_search(query_text, k * 3)
        
        # 3. Entity matching scores
        entity_scores = self._entity_matching_score(query_entities)
        
        # 4. Combine scores
        hybrid_scores = self._combine_scores(dense_scores, sparse_scores, entity_scores)
        
        # 5. Sort and return top-k
        sorted_results = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for chunk_idx, score in sorted_results[:k]:
            results.append((self.chunks[chunk_idx], score))
        
        return results
    
    def _dense_search(self, query_embedding: np.ndarray, k: int) -> Dict[int, float]:
        """Dense vector search using FAISS"""
        # Normalize query
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.dense_index.search(query_embedding, min(k, len(self.chunks)))
        
        # Convert to dict: {chunk_index: score}
        dense_scores = {}
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:  # FAISS returns -1 for empty slots
                dense_scores[int(idx)] = float(score)
        
        return dense_scores
    
    def _sparse_search(self, query_text: str, k: int) -> Dict[int, float]:
        """Sparse keyword search using BM25"""
        if not self.bm25:
            return {}
        
        # Tokenize query
        query_tokens = self._tokenize(query_text)
        
        # Get BM25 scores for all documents
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Normalize scores to 0-1 range
        max_score = max(bm25_scores) if len(bm25_scores) > 0 else 1.0
        if max_score > 0:
            bm25_scores = bm25_scores / max_score
        
        # Convert to dict
        sparse_scores = {i: score for i, score in enumerate(bm25_scores)}
        
        return sparse_scores
    
    def _entity_matching_score(self, query_entities: List[str]) -> Dict[int, float]:
        """Calculate entity overlap score"""
        entity_scores = {}
        
        # Extract entity text (remove category labels)
        query_entity_texts = set()
        for entity in query_entities:
            # Parse "text (CATEGORY)" format
            if '(' in entity:
                text = entity[:entity.rfind('(')].strip().lower()
                query_entity_texts.add(text)
        
        # Calculate overlap for each chunk
        for idx, chunk in enumerate(self.chunks):
            chunk_entity_texts = set()
            for entity in chunk.entities:
                if '(' in entity:
                    text = entity[:entity.rfind('(')].strip().lower()
                    chunk_entity_texts.add(text)
            
            # Calculate Jaccard similarity
            if len(query_entity_texts) > 0:
                intersection = query_entity_texts.intersection(chunk_entity_texts)
                union = query_entity_texts.union(chunk_entity_texts)
                jaccard = len(intersection) / len(union) if len(union) > 0 else 0.0
                entity_scores[idx] = jaccard
            else:
                entity_scores[idx] = 0.0
        
        return entity_scores
    
    def _combine_scores(
        self, 
        dense_scores: Dict[int, float],
        sparse_scores: Dict[int, float],
        entity_scores: Dict[int, float]
    ) -> Dict[int, float]:
        """Combine multiple scoring methods"""
        
        # Get all chunk indices
        all_indices = set(dense_scores.keys()) | set(sparse_scores.keys()) | set(entity_scores.keys())
        
        combined_scores = {}
        for idx in all_indices:
            # Get individual scores (default to 0 if missing)
            dense = dense_scores.get(idx, 0.0)
            sparse = sparse_scores.get(idx, 0.0)
            entity = entity_scores.get(idx, 0.0)
            
            # Weighted combination
            base_score = (dense * self.dense_weight) + (sparse * self.sparse_weight)
            
            # Add entity boost
            final_score = base_score + (entity * self.entity_boost)
            
            combined_scores[idx] = final_score
        
        return combined_scores
    
    def save(self, path: str):
        """Save index to disk"""
        import pickle
        
        # Save FAISS index
        faiss.write_index(self.dense_index, f"{path}/dense_index.faiss")
        
        # Save chunks and BM25
        with open(f"{path}/chunks_and_bm25.pkl", 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'tokenized_corpus': self.tokenized_corpus,
                'bm25': self.bm25
            }, f)
    
    def load(self, path: str):
        """Load index from disk"""
        import pickle
        
        # Load FAISS index
        self.dense_index = faiss.read_index(f"{path}/dense_index.faiss")
        
        # Load chunks and BM25
        with open(f"{path}/chunks_and_bm25.pkl", 'rb') as f:
            data = pickle.load(f)
            self.chunks = data['chunks']
            self.tokenized_corpus = data['tokenized_corpus']
            self.bm25 = data['bm25']


class MedicalCDSSWithHybridSearch:
    """
    Enhanced Medical CDSS with Hybrid Search
    """
    
    def __init__(self, gemini_api_key: str, config):
        import google.generativeai as genai
        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel(config.GEMINI_MODEL)
        self.config = config
        self.embedder = None
        self.vector_store = None  # Will be HybridSearchVectorStore
        self.entity_extractor = None
    
    def ingest_pdf(self, pdf_path: str):
        """PDF ingestion with hybrid indexing"""
        from processors.pdf_processor import PDFProcessor
        from processors.chunker import DynamicChunker
        from processors.entity_extractor import MedicalEntityExtractor, EnhancedChunkProcessor
        from embeddings.medical_embedder import MedicalEmbedder
        
        print("Step 1: Extracting text and tables from PDF...")
        # Use LangChain multi-column extraction
        pdf_processor = PDFProcessor(file_path=pdf_path)
        langchain_documents = pdf_processor.load()
        
        # Convert to text_blocks
        text_blocks = []
        for doc in langchain_documents:
            text_blocks.append({
                'page': doc.metadata['page'],
                'text': doc.page_content,
                'bbox': (0, 0, 0, 0)
            })
        
        # Extract tables
        import fitz
        tables = []
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc):
            try:
                tabs = page.find_tables()
                for table in tabs:
                    try:
                        df = table.to_pandas()
                        tables.append({
                            'page': page_num + 1,
                            'data': df,
                            'text': df.to_string()
                        })
                    except:
                        pass
            except ValueError as e:
                if "not a textpage" not in str(e):
                    print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
            except:
                pass
        doc.close()
        print(f"   ✅ Extracted {len(text_blocks)} text blocks and {len(tables)} tables")
        
        print("Step 2: Creating dynamic chunks...")
        chunker = DynamicChunker(
            min_chunk_size=self.config.MIN_CHUNK_SIZE,
            max_chunk_size=self.config.MAX_CHUNK_SIZE
        )
        chunks = chunker.chunk_text(text_blocks, tables)
        
        print("Step 3: Extracting medical entities...")
        self.entity_extractor = MedicalEntityExtractor(self.config.MEDICAL_NER_MODEL)
        chunk_processor = EnhancedChunkProcessor(self.entity_extractor)
        processed_chunks = chunk_processor.process_chunks(chunks)
        
        print("Step 4: Creating embeddings...")
        self.embedder = MedicalEmbedder(self.config.EMBEDDING_MODEL)
        embeddings = self.embedder.create_embeddings(processed_chunks)
        
        print("Step 5: Building Hybrid Search index (FAISS + BM25)...")
        self.vector_store = HybridSearchVectorStore(self.embedder.dimension)
        self.vector_store.add_chunks(processed_chunks, embeddings)
        
        print("✓ PDF ingestion complete with hybrid search!")
    
    def query(self, user_query: str, top_k: int = 5) -> Dict[str, Any]:
        """Query with hybrid search"""
        print(f"\nProcessing query: {user_query}")
        
        # Extract entities from query
        query_entities = self.entity_extractor.extract_entities(user_query)
        
        # Create enriched query for embedding
        enriched_query = user_query
        if query_entities:
            enriched_query += " | medical_entities_identified: " + ", ".join(query_entities[:15])
        
        # Create query embedding
        query_embedding = self.embedder.encode_query(enriched_query)
        
        # HYBRID SEARCH (Dense + Sparse + Entity)
        print("Performing hybrid search (semantic + keyword + entity)...")
        results = self.vector_store.hybrid_search(
            query_embedding=query_embedding,
            query_text=user_query,
            query_entities=query_entities,
            k=top_k
        )
        
        print(f"✓ Retrieved {len(results)} highly relevant chunks")
        
        # Process results (rest of the code remains same)
        # ... continue with context preparation and response generation
        
        return {
            'search_method': 'hybrid',
            'components': {
                'dense_weight': 0.7,
                'sparse_weight': 0.3,
                'entity_boost': 0.2
            },
            # ... rest of response
        }