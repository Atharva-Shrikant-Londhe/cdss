"""
Main Clinical Decision Support System with MongoDB Atlas Support
Enhanced Query Processing with Entity Extraction
"""

import re
import json
import os
import fitz  # PyMuPDF for table extraction
import google.generativeai as genai
from typing import Dict, Any, List

class MedicalCDSS:
    """Main Clinical Decision Support System with MongoDB/FAISS/Hybrid Support"""
    
    def __init__(self, gemini_api_key: str, config):
        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel(config.GEMINI_MODEL)
        self.config = config
        self.embedder = None
        self.vector_store = None
        self.entity_extractor = None
    
    def _restructure_metadata(self, entities_list: List[str]) -> Dict[str, List[str]]:
        """
        Restructure entities into categorized metadata format.
        
        Args:
            entities_list: List of entity strings in format "text (CATEGORY)"
            
        Returns:
            dict: Metadata dictionary with categorized entities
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
            # Parse entity string format: "text (CATEGORY)"
            if '(' in entity_str and ')' in entity_str:
                text = entity_str[:entity_str.rfind('(')].strip()
                category = entity_str[entity_str.rfind('(')+1:entity_str.rfind(')')].strip()
                
                # Map category to our target categories
                for key, cat_value in TARGET_CATEGORIES.items():
                    if category == cat_value:
                        if text not in metadata[key]:  # Avoid duplicates
                            metadata[key].append(text)
                        break
        
        return metadata
    
    def ingest_pdf(self, pdf_path: str):
        """
        Complete PDF ingestion pipeline with MongoDB/Hybrid/FAISS support
        Uses semantic chunking for optimal accuracy
        
        Args:
            pdf_path: Path to PDF file
        """
        from processors.pdf_processor import PDFProcessor
        from processors.entity_extractor import MedicalEntityExtractor, EnhancedChunkProcessor
        from embeddings.medical_embedder import MedicalEmbedder
        
        # Determine which vector store to use
        use_mongodb = False
        use_hybrid = False
        
        if self.config.USE_MONGODB:
            try:
                from vectorstore.mongodb_store import MongoDBVectorStore
                use_mongodb = True
                print("âœ“ Using MongoDB Atlas Vector Search")
            except ImportError as e:
                print(f"âš ï¸  MongoDB import failed: {e}")
                print("   Falling back to file-based vector store")
                use_mongodb = False
        
        # If not using MongoDB, try hybrid search
        if not use_mongodb:
            try:
                from vectorstore.hybrid_store import HybridSearchVectorStore
                use_hybrid = True
                print("âœ“ Using Hybrid Search (Dense + Sparse + Entity)")
            except ImportError:
                from vectorstore.faiss_store import FAISSVectorStore
                use_hybrid = False
                print("âœ“ Using Dense Search only (FAISS)")
        
        import time
        start_time = time.time()
        
        # Use new LangChain-based multi-column extraction
        pdf_processor = PDFProcessor(file_path=pdf_path)
        langchain_documents = pdf_processor.load()
        
        # Convert LangChain Documents to text_blocks format for semantic chunker
        print(f"\n   📝 Step 1: Converting {len(langchain_documents)} documents to text blocks...")
        step_start = time.time()
        text_blocks = []
        for doc in langchain_documents:
            text_blocks.append({
                'page': doc.metadata['page'],
                'text': doc.page_content,
                'bbox': (0, 0, 0, 0)  # Not needed for semantic chunking
            })
        step_time = time.time() - step_start
        print(f"   ✅ Converted {len(text_blocks)} text blocks")
        print(f"   ⏱️  Step 1 completed in {step_time:.2f} seconds")
        
        # Extract tables separately (using PyMuPDF)
        import fitz
        tables = []
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        print(f"\n   📊 Step 2: Extracting tables from {total_pages} pages...")
        print(f"      (This runs separately for better table detection)")
        step_start = time.time()
        
        for page_num, page in enumerate(doc):
            # Progress every 100 pages
            if (page_num + 1) % 100 == 0 or (page_num + 1) == total_pages:
                print(f"      ⏳ Table extraction: {page_num + 1}/{total_pages} pages ({(page_num + 1)*100//total_pages}%)")
            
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
                # Skip table extraction if textpage error occurs
                if "not a textpage" not in str(e):
                    print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
            except Exception as e:
                pass
        doc.close()
        
        step_time = time.time() - step_start
        print(f"   ✅ Found {len(tables)} tables")
        print(f"   ⏱️  Step 2 completed in {step_time:.2f} seconds")
        print(f"   ✅ Total: {len(text_blocks)} text blocks + {len(tables)} tables\n")
        
        print(f"   🔄 Step 3: Creating chunks...")
        step_start = time.time()
        
        from processors.semantic_chunker import MedicalSemanticChunker
        
        chunker = MedicalSemanticChunker(
            chunk_size=512,
            chunk_overlap=100
        )
        
        chunks = chunker.chunk_text(text_blocks, tables)
        
        step_time = time.time() - step_start
        print(f"   ⏱️  Step 3 completed in {step_time:.2f} seconds")
        
        print(f"\n   🧬 Step 4: Extracting entities...")
        step_start = time.time()
        
        self.entity_extractor = MedicalEntityExtractor(self.config.MEDICAL_NER_MODEL)
        chunk_processor = EnhancedChunkProcessor(self.entity_extractor)
        
        # Extract PDF name from path and remove UUID prefix
        import os
        import re
        pdf_filename = os.path.basename(pdf_path)
        
        # Remove UUID prefix (format: "uuid_originalname.pdf" or "uuid-uuid-uuid-uuid_originalname.pdf")
        # Match pattern: UUID (with hyphens) followed by underscore
        pdf_name = re.sub(r'^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}_', '', pdf_filename)
        # Also handle short UUID format (8 chars)
        pdf_name = re.sub(r'^[a-f0-9]{8}_', '', pdf_name)
        
        processed_chunks = chunk_processor.process_chunks(chunks, source_name=pdf_name)
        
        step_time = time.time() - step_start
        print(f"   ⏱️  Step 4 completed in {step_time:.2f} seconds")
        
        print(f"\n   🔮 Step 5: Creating embeddings...")
        step_start = time.time()
        
        self.embedder = MedicalEmbedder(self.config.EMBEDDING_MODEL)
        embeddings = self.embedder.create_embeddings(processed_chunks)
        
        step_time = time.time() - step_start
        print(f"   ⏱️  Step 5 completed in {step_time:.2f} seconds")
        
        print(f"\n   💾 Step 6: Building vector store...")
        step_start = time.time()
        if use_mongodb:
            self.vector_store = MongoDBVectorStore(
                dimension=self.embedder.dimension,
                connection_string=self.config.MONGODB_CONNECTION_STRING,
                db_name=self.config.MONGODB_DATABASE,
                collection_name=self.config.MONGODB_COLLECTION,
                index_name=self.config.MONGODB_INDEX_NAME
            )
            self.vector_store.add_chunks(processed_chunks, embeddings)
            # Set embedding function for queries
            self.vector_store.set_embedding_function(self.embedder)
            print("   ✅ MongoDB vector store ready!")
            
        elif use_hybrid:
            self.vector_store = HybridSearchVectorStore(self.embedder.dimension)
            self.vector_store.add_chunks(processed_chunks, embeddings)
            print("   ✅ Hybrid search vector store ready!")
            
        else:
            from vectorstore.faiss_store import FAISSVectorStore
            self.vector_store = FAISSVectorStore(self.embedder.dimension)
            self.vector_store.add_chunks(processed_chunks, embeddings)
            print("   ✅ FAISS vector store ready!")
        
        step_time = time.time() - step_start
        print(f"   ⏱️  Step 6 completed in {step_time:.2f} seconds")
        
        total_time = time.time() - start_time
        print(f"\n✅ PDF INGESTION COMPLETE!")
        print(f"⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)\n")
        
        # Print first chunk for verification
        if use_mongodb and hasattr(self.vector_store, 'get_first_chunk'):
            print("\n" + "="*70)
            print("FIRST CHUNK SAMPLE")
            print("="*70)
            first_chunk = self.vector_store.get_first_chunk()
            
            if "error" not in first_chunk:
                import json
                print(json.dumps(first_chunk, indent=2, ensure_ascii=False))
            else:
                print(f"⚠️ {first_chunk['error']}")
            print("="*70)
    
    def _enrich_query_with_entities(self, user_query: str) -> tuple:
        """
        Extract entities from user query and create enriched query for better retrieval.
        
        Args:
            user_query: Original user query text
            
        Returns:
            tuple: (enriched_query, raw_entities, structured_metadata)
        """
        print("Extracting entities from user query...")
        
        # Extract entities from query
        query_entities = self.entity_extractor.extract_entities(user_query)
        
        # Restructure into metadata format
        query_metadata = self._restructure_metadata(query_entities)
        
        # Create enriched query by appending entities (similar to chunk format)
        enriched_query = user_query
        if query_entities:
            entity_str = " | medical_entities_identified: " + ", ".join(query_entities[:15])
            enriched_query += entity_str
        
        print(f"  Found {len(query_entities)} entities in query")
        
        return enriched_query, query_entities, query_metadata
    
    def query(self, user_query: str, top_k: int = None) -> Dict[str, Any]:
        """Process user query and generate clinical recommendations"""
        if top_k is None:
            top_k = self.config.TOP_K_CHUNKS
        
        print(f"\nProcessing query: {user_query}")
        
        # Initialize entity extractor if not already done
        if not self.entity_extractor:
            from processors.entity_extractor import MedicalEntityExtractor
            self.entity_extractor = MedicalEntityExtractor(self.config.MEDICAL_NER_MODEL)
        
        # ENHANCEMENT: Extract entities from query and enrich it
        enriched_query, query_entities, query_metadata = self._enrich_query_with_entities(user_query)
        
        print(f"Original query length: {len(user_query)} chars")
        print(f"Enriched query length: {len(enriched_query)} chars")
        
        # Create embedding using ENRICHED query (not just raw query)
        query_embedding = self.embedder.encode_query(enriched_query)
        
        # Retrieve relevant chunks - check if using hybrid search
        print(f"Searching for top {top_k} relevant chunks...")
        
        # Check if vector store has hybrid_search method
        if hasattr(self.vector_store, 'hybrid_search'):
            print("Using hybrid search (semantic + keyword + entity)...")
            results = self.vector_store.hybrid_search(
                query_embedding=query_embedding,
                query_text=user_query,
                query_entities=query_entities,
                k=top_k
            )
            search_method = "hybrid"
        else:
            print("Using dense search only...")
            results = self.vector_store.search(query_embedding, k=top_k)
            search_method = "dense"
        
        # Prepare context
        context_chunks = []
        entities_set = set()
        chunks_info = []
        
        for chunk, score in results:
            context_chunks.append(f"[Page {chunk.source_page}] {chunk.text}")
            entities_set.update(chunk.entities)
            
            # Store chunk info for UI display with metadata structure
            metadata_dict = self._restructure_metadata(chunk.entities)
            metadata_dict['source'] = chunk.source  # Add source field
            
            chunks_info.append({
                'chunk_id': chunk.chunk_id,
                'page': chunk.source_page,
                'type': chunk.chunk_type,
                'text': chunk.text,
                'metadata': metadata_dict,
                'similarity_score': float(score)
            })
        
        context = "\n\n".join(context_chunks)
        
        # Restructure all retrieved entities (for internal use only)
        retrieved_metadata = self._restructure_metadata(list(entities_set))
        
        # Create prompt for Gemini with both query and context entities
        prompt = self._create_clinical_prompt(
            user_query, 
            context, 
            query_metadata,
            retrieved_metadata
        )
        
        # Generate response
        print("Generating clinical recommendations...")
        response = self.model.generate_content(prompt)
        
        # Parse response
        result = self._parse_response(response.text)
        result['retrieved_chunks'] = len(results)
        result['search_method'] = search_method
        
        # Add query entities to response (KEEP THIS - it's unique info)
        result['query_entities_identified'] = {
            'metadata': query_metadata,
            'total_count': len(query_entities)
        }
        
        # Add chunk details (entities are here per chunk)
        result['chunks_details'] = chunks_info
        
        return result
    
    def _create_clinical_prompt(
        self, 
        query: str, 
        context: str, 
        query_metadata: Dict[str, List[str]],
        retrieved_metadata: Dict[str, List[str]]
    ) -> str:
        """Create structured prompt for Gemini with organized entities"""
        
        # Format query entities
        query_entities_str = self._format_metadata_for_prompt(query_metadata, "Query")
        
        # Format retrieved entities
        retrieved_entities_str = self._format_metadata_for_prompt(retrieved_metadata, "Retrieved Context")
        
        prompt = f"""You are an expert medical AI assistant providing clinical decision support.

USER QUERY (Patient Information):
{query}

MEDICAL ENTITIES EXTRACTED FROM QUERY:
{query_entities_str}

RELEVANT MEDICAL CONTEXT FROM DOCUMENTS:
{context}

MEDICAL ENTITIES FROM RETRIEVED DOCUMENTS:
{retrieved_entities_str}

INSTRUCTIONS:
1. Analyze the patient's symptoms, medical history, or current condition described in the query
2. Cross-reference with the provided medical context and entities from both query and documents
3. Provide evidence-based clinical recommendations
4. Format your response as JSON with the following structure:

{{
  "query_analysis": "Detailed analysis of patient symptoms, history, and key concerns",
  "top_diagnoses": [
    {{
      "diagnosis": "name",
      "confidence": "high/medium/low",
      "reasoning": "detailed explanation based on symptoms and context",
      "supporting_evidence": "specific evidence from the context"
    }},
    ... (up to 5)
  ],
  "top_medications": [
    {{
      "medication": "name",
      "indication": "why prescribed for these symptoms",
      "considerations": "dosage, contraindications, and precautions based on patient history"
    }},
    ... (up to 5)
  ],
  "top_lab_tests": [
    {{
      "test": "name",
      "purpose": "what it will diagnose or rule out",
      "priority": "urgent/routine",
      "expected_findings": "what to look for"
    }},
    ... (up to 5)
  ],
  "clinical_notes": "Important warnings, red flags, or additional considerations based on patient history and symptoms"
}}

IMPORTANT:
- Base recommendations strictly on the patient's symptoms/history and the provided context
- Consider patient history, age, sex, and existing conditions when making recommendations
- If context is insufficient, note this limitation
- Prioritize patient safety in all recommendations
"""
        return prompt
    
    def _format_metadata_for_prompt(self, metadata: Dict[str, List[str]], source: str) -> str:
        """Format metadata dictionary for prompt inclusion"""
        lines = [f"{source} Entities:"]
        for category, terms in metadata.items():
            if terms:
                lines.append(f"  - {category.upper()}: {', '.join(terms)}")
        
        if len(lines) == 1:  # Only header, no entities
            return f"{source} Entities: None"
        
        return "\n".join(lines)
    
    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse Gemini response"""
        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result
            else:
                return {"error": "Could not parse response", "raw_response": response_text}
        except json.JSONDecodeError:
            return {"error": "Invalid JSON response", "raw_response": response_text}
    
    def save_vector_store(self, path: str = None):
        """Save the vector store"""
        if path is None:
            path = self.config.VECTOR_STORE_PATH
        if self.vector_store:
            self.vector_store.save(path)
            print(f" Vector store saved to {path}")
    
    def load_vector_store(self, path: str = None):
        """Load existing vector store - auto-detects MongoDB/FAISS/Hybrid format"""
        from embeddings.medical_embedder import MedicalEmbedder
        from processors.entity_extractor import MedicalEntityExtractor
        
        if path is None:
            path = self.config.VECTOR_STORE_PATH
        
        if not self.embedder:
            self.embedder = MedicalEmbedder(self.config.EMBEDDING_MODEL)
        
        if not self.entity_extractor:
            self.entity_extractor = MedicalEntityExtractor(self.config.MEDICAL_NER_MODEL)
        
        # TRY MONGODB FIRST (if enabled)
        if self.config.USE_MONGODB:
            try:
                from vectorstore.mongodb_store import MongoDBVectorStore
                print("Attempting to load from MongoDB Atlas...")
                
                self.vector_store = MongoDBVectorStore(
                    dimension=self.embedder.dimension,
                    connection_string=self.config.MONGODB_CONNECTION_STRING,
                    db_name=self.config.MONGODB_DATABASE,
                    collection_name=self.config.MONGODB_COLLECTION,
                    index_name=self.config.MONGODB_INDEX_NAME
                )
                self.vector_store.load(path)
                self.vector_store.set_embedding_function(self.embedder)
                print(f" MongoDB vector store loaded")
                
                if hasattr(self.vector_store, 'chunks'):
                    print(f"   Loaded {len(self.vector_store.chunks)} chunks")
                
                return
                
            except Exception as e:
                print(f"  MongoDB load failed: {e}")
                print("   Falling back to file-based vector store...")
        
        # AUTO-DETECT FILE-BASED FORMAT
        is_faiss_format = os.path.exists(f"{path}.faiss")
        is_hybrid_format = os.path.exists(f"{path}/dense_index.faiss")
        
        if is_hybrid_format:
            print("Detected: Hybrid Search format")
            try:
                from vectorstore.hybrid_store import HybridSearchVectorStore
                self.vector_store = HybridSearchVectorStore(self.embedder.dimension)
                self.vector_store.load(path)
                print(f"âœ… Hybrid vector store loaded from {path}")
                return
            except Exception as e:
                print(f"Failed to load as Hybrid: {e}")
                # Fall through to try FAISS
        
        if is_faiss_format:
            print("Detected: FAISS format")
            from vectorstore.faiss_store import FAISSVectorStore
            self.vector_store = FAISSVectorStore(self.embedder.dimension)
            self.vector_store.load(path)
            print(f"âœ… FAISS vector store loaded from {path}")
            return
        
        # Neither format found
        raise FileNotFoundError(
            f"No vector store found at {path}\n"
            f"Checked for:\n"
            f"  - MongoDB Atlas (if USE_MONGODB=true)\n"
            f"  - {path}.faiss (FAISS format)\n"
            f"  - {path}/dense_index.faiss (Hybrid format)"
        )
    
    def close(self):
        """Close connections (especially for MongoDB)"""
        if self.vector_store and hasattr(self.vector_store, 'close'):
            self.vector_store.close()
            print(" Vector store connections closed")