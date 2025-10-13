"""
LangChain MongoDB Atlas Vector Store Implementation for Medical CDSS
Version: 5.3 - FIXED: Multi-PDF support with proper chunk list management
CRITICAL FIXES: 
  1. add_chunks() now EXTENDS existing chunks instead of overwriting
  2. Proper chunk_index tracking across multiple PDFs
  3. Entity reconstruction from categorized metadata
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_core.documents import Document
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel
import time

class MongoDBVectorStore:
    """
    MongoDB Atlas Vector Store with Complete Metadata Structure
    - Stores categorized entities matching query response format
    - Supports hybrid search (semantic + entity matching)
    - FIXED: Properly handles multiple PDF uploads
    """

    def __init__(
        self,
        dimension: int,
        connection_string: str,
        db_name: str = "medical_cdss",
        collection_name: str = "medical_chunks",
        index_name: str = "vector_index"
    ):
        self.dimension = dimension
        self.connection_string = connection_string
        self.db_name = db_name
        self.collection_name = collection_name
        self.index_name = index_name

        # Initialize MongoDB client
        self.client = MongoClient(connection_string)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]

        self.vector_store = None
        self.chunks = []  # Initialize as empty list
        self.embedder = None

        print(f"✅ MongoDB Vector Store initialized")
        print(f"   Database: {db_name}")
        print(f"   Collection: {collection_name}")
        print(f"   Index: {index_name}")

    def _restructure_metadata(self, entities_list: List[str]) -> Dict[str, List[str]]:
        """
        Restructure entities into categorized metadata format.
        MUST match the format used in medical_cdss.py

        Args:
            entities_list: List of entity strings in format "text (CATEGORY)"

        Returns:
            dict: Categorized metadata dictionary
        """
        TARGET_CATEGORIES = {
            'age': 'AGE',
            'sex': 'SEX',
            'biological_structure': 'BIOLOGICAL_STRUCTURE',
            'sign_symptom': 'SIGN_SYMPTOM',
            'duration': 'DURATION',
            'history': 'HISTORY',
            'family_history': 'FAMILY_HISTORY',
            'diagnostic_procedure': 'DIAGNOSTIC_PROCEDURE',
            'disease_disorder': 'DISEASE_DISORDER'
        }

        metadata = {key: [] for key in TARGET_CATEGORIES.keys()}

        for entity_str in entities_list:
            if "(" in entity_str and ")" in entity_str:
                text = entity_str[:entity_str.rfind("(")].strip()
                category = entity_str[entity_str.rfind("(") + 1:entity_str.rfind(")")].strip()

                for key, cat_value in TARGET_CATEGORIES.items():
                    if category == cat_value:
                        if text not in metadata[key]:
                            metadata[key].append(text)
                        break

        return metadata

    def ensure_collection_exists(self):
        """Ensure the collection exists"""
        try:
            existing_collections = self.db.list_collection_names()
            if self.collection_name not in existing_collections:
                print(f"📂 Creating collection: {self.collection_name}")
                dummy_doc = {
                    "dummy": True,
                    "text": "initialization",
                    "embedding": [0.0] * self.dimension,
                    "metadata": {}
                }
                result = self.collection.insert_one(dummy_doc)
                self.collection.delete_one({"_id": result.inserted_id})
                print(f"✅ Collection created")
        except Exception as e:
            print(f"❌ Error ensuring collection exists: {e}")
            raise

    def ensure_vector_index(self):
        """Create vector search index if it doesn't exist"""
        try:
            self.ensure_collection_exists()

            existing_indexes = list(self.collection.list_search_indexes())
            index_exists = any(idx.get("name") == self.index_name for idx in existing_indexes)

            if index_exists:
                print(f"✅ Vector search index '{self.index_name}' ready")
                return

            print(f"🔨 Creating vector search index: {self.index_name}")

            search_index_model = SearchIndexModel(
                definition={
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": self.dimension,
                            "similarity": "cosine"
                        },
                        {
                            "type": "filter",
                            "path": "metadata.type"
                        },
                        {
                            "type": "filter",
                            "path": "metadata.page"
                        },
                        {
                            "type": "filter",
                            "path": "metadata.source"
                        }
                    ]
                },
                name=self.index_name,
                type="vectorSearch"
            )

            result = self.collection.create_search_index(model=search_index_model)
            print(f"✅ Index creation initiated: {result}")

            print("⏳ Waiting for index to be ready (30-60 seconds)...")
            max_wait = 120
            wait_time = 0
            while wait_time < max_wait:
                time.sleep(5)
                wait_time += 5

                indexes = list(self.collection.list_search_indexes())
                for idx in indexes:
                    if idx.get("name") == self.index_name:
                        status = idx.get("status", "UNKNOWN")
                        if status == "READY":
                            print("✅ Vector search index is ready!")
                            return
                        elif wait_time % 15 == 0:
                            print(f"   Status: {status} ({wait_time}s)")
                        break

            print("⚠️ Index still building (may take a few more minutes)")

        except Exception as e:
            print(f"❌ Error ensuring vector index: {e}")
            raise

    def add_chunks(self, chunks: List, embeddings: np.ndarray):
        """
        Add chunks with embeddings to MongoDB with COMPLETE metadata structure
        FIXED: Now EXTENDS existing chunks instead of overwriting
        """
        print(f"📥 Adding {len(chunks)} chunks to MongoDB...")

        # ✅ FIX: EXTEND existing chunks instead of overwriting
        if not hasattr(self, 'chunks') or self.chunks is None:
            self.chunks = []
        
        # Store starting position for chunk_index
        starting_chunk_index = len(self.chunks)
        
        # Append new chunks to existing list
        self.chunks.extend(chunks)
        
        print(f"   📊 Total chunks after adding: {len(self.chunks)}")
        print(f"   📊 New chunks range: {starting_chunk_index} to {len(self.chunks)-1}")
        
        self.ensure_vector_index()

        texts = []
        metadatas = []
        embedding_list = embeddings.tolist()
        
        for i, chunk in enumerate(chunks):
            # CRITICAL: Restructure entities into CATEGORIZED format
            categorized_metadata = self._restructure_metadata(chunk.entities)

            # Create metadata matching EXACT response structure
            metadata = {
                # Primary fields
                "chunk_id": int(chunk.chunk_id),
                "page": int(chunk.source_page),
                "type": str(chunk.chunk_type),
                "chunk_index": starting_chunk_index + i,  # ✅ Use global index
                "source": str(chunk.source) if chunk.source else None,

                # Entity metadata - CATEGORIZED format
                "age": categorized_metadata.get("age", []),
                "sex": categorized_metadata.get("sex", []),
                "biological_structure": categorized_metadata.get("biological_structure", []),
                "sign_symptom": categorized_metadata.get("sign_symptom", []),
                "duration": categorized_metadata.get("duration", []),
                "history": categorized_metadata.get("history", []),
                "family_history": categorized_metadata.get("family_history", []),
                "diagnostic_procedure": categorized_metadata.get("diagnostic_procedure", []),
                "disease_disorder": categorized_metadata.get("disease_disorder", [])
            }

            enriched_text = chunk.text
            texts.append(enriched_text)
            metadatas.append(metadata)

        # Debug: Check metadata before insertion
        print(f"🔍 Inserting documents with categorized metadata...")
        if metadatas:
            sample = metadatas[0]
            print(f"   📋 Sample metadata (first new chunk):")
            print(f"      - chunk_id: {sample.get('chunk_id')}")
            print(f"      - chunk_index: {sample.get('chunk_index')}")
            print(f"      - source: {sample.get('source')}")
            print(f"      - page: {sample.get('page')}")

        # Direct MongoDB insertion
        try:
            documents_to_insert = []
            for i, (text, metadata, embedding) in enumerate(zip(texts, metadatas, embedding_list)):
                doc = {
                    "text": text,
                    "embedding": embedding,
                    "metadata": metadata
                }
                documents_to_insert.append(doc)
            
            # Insert all documents at once
            if documents_to_insert:
                self.collection.insert_many(documents_to_insert)
                print(f"   ✅ Inserted {len(documents_to_insert)} documents directly to MongoDB")
            
            # Create/Update LangChain wrapper for querying
            from langchain_core.embeddings import Embeddings

            class PrecomputedEmbeddings(Embeddings):
                def __init__(self, embeddings_list):
                    self.embeddings_list = embeddings_list
                    self.index = 0

                def embed_documents(self, texts: List[str]) -> List[List[float]]:
                    result = self.embeddings_list[self.index:self.index + len(texts)]
                    self.index += len(texts)
                    return result

                def embed_query(self, text: str) -> List[float]:
                    return self.embeddings_list[0] if self.embeddings_list else [0.0] * self.dimension

            embedding_function = PrecomputedEmbeddings(embedding_list)
            
            # Create LangChain vector store wrapper
            self.vector_store = MongoDBAtlasVectorSearch(
                collection=self.collection,
                embedding=embedding_function,
                index_name=self.index_name,
                text_key="text",
                embedding_key="embedding"
            )

            print(f"✅ Successfully added {len(chunks)} chunks to MongoDB Atlas")

            doc_count = self.collection.count_documents({"dummy": {"$ne": True}})
            print(f"📊 Total documents in collection: {doc_count}")

            # Show source distribution
            pipeline = [
                {"$match": {"dummy": {"$ne": True}}},
                {"$group": {"_id": "$metadata.source", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}}
            ]
            
            source_stats = list(self.collection.aggregate(pipeline))
            if source_stats:
                print(f"   📊 Source Distribution:")
                for stat in source_stats:
                    source = stat['_id'] or 'null'
                    count = stat['count']
                    print(f"      - {source}: {count} chunks")

        except Exception as e:
            print(f"❌ Error adding documents to MongoDB: {e}")
            raise

    def hybrid_search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        query_entities: List[str],
        k: int = 5
    ) -> List[Tuple]:
        """
        Hybrid search combining vector similarity + entity matching

        Returns:
            List of (chunk, score) tuples
        """
        print(f"🔍 hybrid_search called with k={k}")
        print(f"   Chunks available: {len(self.chunks) if self.chunks else 0}")
        print(f"   Vector store initialized: {self.vector_store is not None}")

        # Check chunks first (more important)
        if not self.chunks or len(self.chunks) == 0:
            raise ValueError("No chunks loaded. Please upload PDFs first.")
        
        # Vector store is needed for searching MongoDB
        if not self.vector_store:
            raise ValueError("Vector store wrapper not initialized. This is a loading bug - please restart the server.")

        print("🔍 Performing hybrid search (semantic + entity matching)...")

        # Get 2x candidates for re-ranking
        vector_results = self.search(query_embedding, k=k*2)

        # Extract query entity texts
        query_entity_texts = set()
        for entity in query_entities:
            if "(" in entity:
                text = entity[:entity.rfind("(")].strip().lower()
                query_entity_texts.add(text)

        # Re-rank based on entity overlap
        scored_results = []
        for chunk, base_score in vector_results:
            chunk_entity_texts = set()
            for entity in chunk.entities:
                if "(" in entity:
                    text = entity[:entity.rfind("(")].strip().lower()
                    chunk_entity_texts.add(text)

            # Calculate Jaccard similarity for entity overlap
            if len(query_entity_texts) > 0:
                intersection = query_entity_texts.intersection(chunk_entity_texts)
                union = query_entity_texts.union(chunk_entity_texts)
                entity_score = len(intersection) / len(union) if len(union) > 0 else 0.0
            else:
                entity_score = 0.0

            # Combined score: 70% vector + 30% entity
            final_score = 0.7 * base_score + 0.3 * entity_score
            scored_results.append((chunk, final_score))

        scored_results.sort(key=lambda x: x[1], reverse=True)

        print(f"✅ Retrieved {min(k, len(scored_results))} chunks using hybrid search")

        return scored_results[:k]

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Tuple]:
        """
        Vector similarity search with clean logging
        """
        print(f"🔍 search called with k={k}")
        print(f"   Chunks available: {len(self.chunks) if self.chunks else 0}")
        print(f"   Vector store initialized: {self.vector_store is not None}")

        # Check chunks first
        if not self.chunks or len(self.chunks) == 0:
            raise ValueError("No chunks loaded. Please upload PDFs first.")
        
        # Vector store is needed for MongoDB operations
        if not self.vector_store:
            raise ValueError("Vector store wrapper not initialized. This is a loading bug - please restart the server.")

        query_vector = query_embedding[0].tolist() if query_embedding.ndim > 1 else query_embedding.tolist()

        print(f"🔍 Performing vector search...")
        print(f"   Requesting: {k} results from {len(self.chunks)} chunks")

        try:
            # Debug: Check collection state
            total_docs = self.collection.count_documents({"dummy": {"$ne": True}})
            print(f"   📊 Total documents in collection: {total_docs}")
            
            # Debug: Check if index exists
            indexes = list(self.collection.list_search_indexes())
            index_found = False
            for idx in indexes:
                if idx.get("name") == self.index_name:
                    index_found = True
                    print(f"   ✓ Index '{self.index_name}' status: {idx.get('status', 'UNKNOWN')}")
                    break
            
            if not index_found:
                print(f"   ⚠️ WARNING: Index '{self.index_name}' not found!")
                print(f"   Available indexes: {[idx.get('name') for idx in indexes]}")
            
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": self.index_name,
                        "path": "embedding",
                        "queryVector": query_vector,
                        "numCandidates": max(k * 20, 100),
                        "limit": k
                    }
                },
                {
                    "$project": {
                        "_id": 1,
                        "text": 1,
                        "metadata": 1,
                        "score": {"$meta": "vectorSearchScore"}
                    }
                }
            ]

            if filter_dict:
                pipeline[0]["$vectorSearch"]["filter"] = filter_dict

            print(f"   🔍 Executing vector search pipeline...")
            cursor = self.collection.aggregate(pipeline)
            docs = list(cursor)
            print(f"   📥 Retrieved {len(docs)} documents from MongoDB")

            if len(docs) == 0:
                print("⚠️ No results from vector search!")
                print("   Possible causes:")
                print("   1. Index not ready (wait 30-60 seconds after creation)")
                print("   2. Query vector dimension mismatch")
                print("   3. Index configuration issue")
                return []

            # Match results using chunk_index
            results = []
            for i, doc in enumerate(docs):
                metadata = doc.get("metadata", {})
                score = doc.get("score", 0.0)
                chunk_index = metadata.get("chunk_index")
                source = metadata.get("source", "unknown")

                if chunk_index is not None and 0 <= chunk_index < len(self.chunks):
                    results.append((self.chunks[chunk_index], score))
                    if i < 3:  # Log first few results
                        print(f"   ✓ Doc {i}: chunk_index={chunk_index}, source={source}, score={score:.4f}")
                else:
                    print(f"   ⚠️ Doc {i}: chunk_index={chunk_index} out of range (0-{len(self.chunks)-1})")

            print(f"✅ Successfully retrieved {len(results)} chunks (from {len(docs)} MongoDB docs)")

            return results

        except Exception as e:
            print(f"❌ Error during search: {e}")
            import traceback
            traceback.print_exc()
            raise

    def get_first_chunk(self) -> Dict[str, Any]:
        """
        Retrieve the first chunk from MongoDB in EXACT response format

        Returns:
            Dictionary matching query response structure
        """
        try:
            doc = self.collection.find_one({"dummy": {"$ne": True}})

            if not doc:
                return {"error": "No chunks found in database"}

            metadata = doc.get("metadata", {})

            # Return in EXACT format
            chunk_data = {
                "chunk_id": metadata.get("chunk_id"),
                "page": metadata.get("page"),
                "type": metadata.get("type"),
                "text": doc.get("text", ""),
                "metadata": {
                    "source": metadata.get("source"),
                    "age": metadata.get("age", []),
                    "sex": metadata.get("sex", []),
                    "biological_structure": metadata.get("biological_structure", []),
                    "sign_symptom": metadata.get("sign_symptom", []),
                    "duration": metadata.get("duration", []),
                    "history": metadata.get("history", []),
                    "family_history": metadata.get("family_history", []),
                    "diagnostic_procedure": metadata.get("diagnostic_procedure", []),
                    "disease_disorder": metadata.get("disease_disorder", [])
                }
            }

            return chunk_data

        except Exception as e:
            return {"error": f"Failed to retrieve first chunk: {str(e)}"}

    def set_embedding_function(self, embedder):
        """Set the embedding function for query encoding"""
        from langchain_core.embeddings import Embeddings

        class MedicalEmbedderWrapper(Embeddings):
            def __init__(self, medical_embedder):
                self.embedder = medical_embedder

            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                from models.data_models import Chunk
                temp_chunks = [Chunk(text=t, entities=[], chunk_id=i, source_page=1, chunk_type="text") 
                              for i, t in enumerate(texts)]
                embeddings = self.embedder.create_embeddings(temp_chunks)
                return embeddings.tolist()

            def embed_query(self, text: str) -> List[float]:
                embedding = self.embedder.encode_query(text)
                return embedding[0].tolist() if embedding.ndim > 1 else embedding.tolist()

        self.embedder = embedder

        if self.vector_store:
            self.vector_store.embedding = MedicalEmbedderWrapper(embedder)
            print("✅ Embedding function updated")

    def save(self, path: str):
        """MongoDB data is auto-persisted"""
        print("💾 MongoDB vector store is automatically persisted")
        print(f"   Data stored in: {self.db_name}.{self.collection_name}")

    def load(self, path: str):
        """
        Load vector store from MongoDB
        CRITICAL FIX: Now properly initializes vector_store wrapper
        """
        print(f"📂 Loading from MongoDB...")
        print(f"   Database: {self.db_name}")
        print(f"   Collection: {self.collection_name}")

        doc_count = self.collection.count_documents({"dummy": {"$ne": True}})
        print(f"   📊 Total documents found: {doc_count}")

        if doc_count == 0:
            raise ValueError(
                f"No documents found in {self.db_name}.{self.collection_name}. "
                f"Please upload a PDF first."
            )

        print(f"✅ Found {doc_count} documents")

        # Reconstruct chunks
        documents = list(self.collection.find({"dummy": {"$ne": True}}).sort("metadata.chunk_index", 1))

        print(f"   📥 Retrieved {len(documents)} documents from MongoDB")

        self.chunks = []
        for i, doc in enumerate(documents):
            metadata = doc.get("metadata", {})

            chunk_id = metadata.get("chunk_id", metadata.get("chunk_index", 0))
            
            # Only print progress for first/last few chunks to avoid spam
            if i < 3 or i >= len(documents) - 3:
                print(f"   📄 Document {i+1}: chunk_id={chunk_id}, source={metadata.get('source', 'N/A')}, page={metadata.get('page', 'N/A')}")

            # *** CRITICAL FIX: Reconstruct entities from categorized metadata ***
            # MongoDB stores entities in categorized format (age, sex, sign_symptom, etc.)
            # We need to convert them back to entity list format for Chunk object
            
            reconstructed_entities = []
            
            # Map category keys back to their uppercase labels
            CATEGORY_MAP = {
                'age': 'AGE',
                'sex': 'SEX',
                'biological_structure': 'BIOLOGICAL_STRUCTURE',
                'sign_symptom': 'SIGN_SYMPTOM',
                'duration': 'DURATION',
                'history': 'HISTORY',
                'family_history': 'FAMILY_HISTORY',
                'diagnostic_procedure': 'DIAGNOSTIC_PROCEDURE',
                'disease_disorder': 'DISEASE_DISORDER'
            }
            
            # Extract entities from each category
            for category_key, category_label in CATEGORY_MAP.items():
                entity_texts = metadata.get(category_key, [])
                for entity_text in entity_texts:
                    # Reconstruct entity in format "text (CATEGORY)"
                    entity_str = f"{entity_text} ({category_label})"
                    reconstructed_entities.append(entity_str)
            
            # Debug: Show entity reconstruction for first few chunks
            if i < 2:
                print(f"      ✓ Reconstructed {len(reconstructed_entities)} entities")

            from models.data_models import Chunk
            chunk = Chunk(
                text=doc.get("text", ""),
                entities=reconstructed_entities,  # Use reconstructed entities
                chunk_id=chunk_id,
                source_page=metadata.get("page", 0),
                chunk_type=metadata.get("type", "text"),
                source=metadata.get("source")  # Preserve source
            )
            self.chunks.append(chunk)

        print(f"✅ Loaded {len(self.chunks)} chunks")
        
        if len(self.chunks) == 0:
            print("⚠️ WARNING: No chunks were reconstructed!")
        else:
            print(f"   ✓ First chunk: ID={self.chunks[0].chunk_id}, Source={self.chunks[0].source}, Page={self.chunks[0].source_page}")
            print(f"   ✓ Last chunk: ID={self.chunks[-1].chunk_id}, Source={self.chunks[-1].source}, Page={self.chunks[-1].source_page}")
            
            # Show source distribution
            source_counts = {}
            for chunk in self.chunks:
                source = chunk.source or "null"
                source_counts[source] = source_counts.get(source, 0) + 1
            
            print(f"   📊 Loaded chunks by source:")
            for source, count in source_counts.items():
                print(f"      - {source}: {count} chunks")
        
        # *** CRITICAL FIX: Initialize vector_store after loading chunks ***
        print(f"   🔧 Initializing LangChain vector store wrapper...")
        
        from langchain_core.embeddings import Embeddings
        
        class DummyEmbeddings(Embeddings):
            """Dummy embeddings class for querying (actual embeddings already in MongoDB)"""
            def __init__(self, dimension):
                self.dimension = dimension
            
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                # This should not be called during querying
                return [[0.0] * self.dimension for _ in texts]
            
            def embed_query(self, text: str) -> List[float]:
                # This will be replaced by actual embedder later
                return [0.0] * self.dimension
        
        # Create LangChain wrapper
        dummy_embeddings = DummyEmbeddings(self.dimension)
        
        self.vector_store = MongoDBAtlasVectorSearch(
            collection=self.collection,
            embedding=dummy_embeddings,
            index_name=self.index_name,
            text_key="text",
            embedding_key="embedding"
        )
        
        print(f"✅ Vector store wrapper initialized")
        print(f"🚀 Ready for querying!")

    def close(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            print("✅ MongoDB connection closed")