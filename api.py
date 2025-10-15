"""
FastAPI REST API for Medical CDSS RAG System with MongoDB Atlas
Version: 4.3 - FIXED: Multi-PDF support with proper vector store management
File: api.py
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
import shutil
import uvicorn
from datetime import datetime
import uuid
import traceback
from pymongo import MongoClient
import re

from config import Config
from cdss.medical_cdss import MedicalCDSS

app = FastAPI(
    title="Medical CDSS RAG API - Multi-User MongoDB Atlas",
    description="Clinical Decision Support System with Multi-User Support and MongoDB Atlas",
    version="4.3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = Config()
processing_jobs = {}
user_cdss_instances = {}

mongodb_client = None
tracking_db = None

MAX_PDFS_PER_USER = 3

class QueryRequest(BaseModel):
    query: str = Field(..., description="Patient information or clinical query", min_length=10)
    top_k: Optional[int] = Field(5, description="Number of chunks to retrieve", ge=1, le=20)
    unique_user_id: str = Field(..., description="Unique user identifier")

class QueryResponse(BaseModel):
    query_analysis: str
    top_diagnoses: List[Dict[str, Any]]
    top_medications: List[Dict[str, Any]]
    top_lab_tests: List[Dict[str, Any]]
    clinical_notes: str
    retrieved_chunks: int
    search_method: str
    query_entities_identified: Dict[str, Any]
    chunks_details: Optional[List[Dict[str, Any]]] = None
    timestamp: str

class JobStatus(BaseModel):
    job_id: str
    status: str
    message: str
    progress: Optional[str] = None
    error: Optional[str] = None
    timestamp: str

class UserInfo(BaseModel):
    unique_user_id: str
    user_name: str
    pdfs_uploaded: int
    remaining_pdfs: int
    created_at: str
    last_updated: str

def get_or_create_user_id(user_name: str) -> tuple:
    """
    Create a new unique user ID for each registration.
    Even if names are identical, each user gets a unique ID.
    Users must save their unique_user_id to access their data later.
    """
    print(f"📝 Registering user: {user_name}")
    normalized_name = user_name.strip().replace(" ", "_").lower()
    
    # Always create new user with unique ID
    unique_id = f"{normalized_name}_{str(uuid.uuid4())[:8]}"
    print(f"   Generated ID: {unique_id}")
    
    try:
        tracking_db.users.insert_one({
            "unique_user_id": unique_id,
            "user_name": user_name,
            "normalized_name": normalized_name,
            "pdfs_uploaded": 0,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        })
        print(f"✅ User registered successfully: {unique_id}")
    except Exception as e:
        print(f"❌ Error inserting user: {e}")
        raise
    
    return unique_id, True  # Always returns True (new user)

def check_user_pdf_limit(user_id: str) -> tuple:
    user_data = tracking_db.users.find_one({"unique_user_id": user_id})
    if not user_data:
        raise ValueError(f"User ID {user_id} not found")
    
    current_count = user_data.get("pdfs_uploaded", 0)
    remaining = MAX_PDFS_PER_USER - current_count
    can_upload = current_count < MAX_PDFS_PER_USER
    
    return can_upload, current_count, remaining

def increment_user_pdf_count(user_id: str):
    tracking_db.users.update_one(
        {"unique_user_id": user_id},
        {
            "$inc": {"pdfs_uploaded": 1},
            "$set": {"last_updated": datetime.now().isoformat()}
        }
    )

def get_user_collection_name(user_id: str) -> str:
    return f"user_{user_id}"

def process_pdf_background(job_id: str, pdf_path: str, user_id: str, user_name: str):
    """
    Background task to process PDF for a specific user
    FIXED: Properly appends to existing MongoDB data without overwriting chunks
    """
    global processing_jobs, user_cdss_instances

    try:
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["progress"] = "Initializing user-specific CDSS..."
        
        user_collection = get_user_collection_name(user_id)
        
        # Get or create CDSS instance
        if user_id not in user_cdss_instances:
            processing_jobs[job_id]["progress"] = "Creating user vector store..."
            
            user_config = Config()
            user_config.MONGODB_COLLECTION = user_collection
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"
            
            user_cdss_instances[user_id] = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )
        
        cdss = user_cdss_instances[user_id]
        
        # Check if this is the first PDF or subsequent PDF
        try:
            existing_doc_count = 0
            if hasattr(cdss, 'vector_store') and cdss.vector_store:
                if hasattr(cdss.vector_store, 'collection'):
                    existing_doc_count = cdss.vector_store.collection.count_documents({"dummy": {"$ne": True}})
            else:
                # Try to connect to existing collection
                from pymongo import MongoClient
                temp_client = MongoClient(config.MONGODB_CONNECTION_STRING)
                temp_collection = temp_client[config.MONGODB_DATABASE][user_collection]
                existing_doc_count = temp_collection.count_documents({"dummy": {"$ne": True}})
                temp_client.close()
            
            is_first_pdf = (existing_doc_count == 0)
            print(f"\n{'='*70}")
            print(f"PDF Upload Context:")
            print(f"  Existing chunks in DB: {existing_doc_count}")
            print(f"  Is first PDF: {is_first_pdf}")
            print(f"{'='*70}\n")
            
        except:
            is_first_pdf = True
            existing_doc_count = 0
        
        if is_first_pdf:
            # First PDF - use normal ingestion
            print("📄 Processing FIRST PDF for this user...")
            processing_jobs[job_id]["progress"] = "Extracting text and entities (first PDF)..."
            cdss.ingest_pdf(pdf_path)
            
        else:
            # Subsequent PDF - manually process and APPEND to existing data
            print("📄 Processing ADDITIONAL PDF (appending to existing data)...")
            processing_jobs[job_id]["progress"] = "Processing additional PDF..."
            
            from processors.pdf_processor import PDFProcessor
            from processors.semantic_chunker import MedicalSemanticChunker
            from processors.entity_extractor import MedicalEntityExtractor, EnhancedChunkProcessor
            from embeddings.medical_embedder import MedicalEmbedder
            
            # Reuse existing components
            if not cdss.entity_extractor:
                from processors.entity_extractor import MedicalEntityExtractor
                cdss.entity_extractor = MedicalEntityExtractor(config.MEDICAL_NER_MODEL)
            
            if not cdss.embedder:
                from embeddings.medical_embedder import MedicalEmbedder
                cdss.embedder = MedicalEmbedder(config.EMBEDDING_MODEL)
            
            # Extract PDF name (remove UUID prefix)
            pdf_filename = os.path.basename(pdf_path)
            pdf_name = re.sub(r'^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}_', '', pdf_filename)
            pdf_name = re.sub(r'^[a-f0-9]{8}_', '', pdf_name)
            print(f"   📖 Source Name: '{pdf_name}'")
            
            # Process new PDF with LangChain multi-column extraction
            pdf_processor = PDFProcessor(file_path=pdf_path)
            langchain_documents = pdf_processor.load()
            
            # Convert to text_blocks format
            import time
            print(f"\n   📝 Step 1: Converting {len(langchain_documents)} documents to text blocks...")
            step_start = time.time()
            text_blocks = []
            for doc in langchain_documents:
                text_blocks.append({
                    'page': doc.metadata['page'],
                    'text': doc.page_content,
                    'bbox': (0, 0, 0, 0)
                })
            step_time = time.time() - step_start
            print(f"   ✅ Converted {len(text_blocks)} text blocks")
            print(f"   ⏱️  Step 1 completed in {step_time:.2f} seconds")
            
            # Extract tables separately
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
                    if "not a textpage" not in str(e):
                        print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
                except:
                    pass
            doc.close()
            step_time = time.time() - step_start
            print(f"   ✅ Found {len(tables)} tables")
            print(f"   ⏱️  Step 2 completed in {step_time:.2f} seconds")
            print(f"   ✅ Total: {len(text_blocks)} text blocks + {len(tables)} tables\n")
            
            print(f"   🔄 Step 3: Creating chunks...")
            step_start = time.time()
            chunker = MedicalSemanticChunker(
                chunk_size=512,
                chunk_overlap=100
            )
            chunks = chunker.chunk_text(text_blocks, tables)
            step_time = time.time() - step_start
            print(f"   ⏱️  Step 3 completed in {step_time:.2f} seconds")
            
            print(f"\n   🧬 Step 4: Extracting entities...")
            step_start = time.time()
            chunk_processor = EnhancedChunkProcessor(cdss.entity_extractor)
            new_chunks = chunk_processor.process_chunks(chunks, source_name=pdf_name)
            step_time = time.time() - step_start
            print(f"   ⏱️  Step 4 completed in {step_time:.2f} seconds")
            
            # Verify source is set
            if new_chunks:
                print(f"   ✅ Created {len(new_chunks)} chunks with source: '{new_chunks[0].source}'")
            
            # Create embeddings for new chunks only
            print(f"\n   🔮 Step 5: Creating embeddings...")
            step_start = time.time()
            new_embeddings = cdss.embedder.create_embeddings(new_chunks)
            step_time = time.time() - step_start
            print(f"   ⏱️  Step 5 completed in {step_time:.2f} seconds")
            
            # APPEND to existing MongoDB data
            print(f"\n   💾 Step 6: Storing in MongoDB...")
            step_start = time.time()
            print(f"      Appending {len(new_chunks)} chunks to existing {existing_doc_count} chunks...")
            
            # Ensure vector store is loaded
            if not cdss.vector_store:
                metadata_path = f"data/user_metadata/{user_id}"
                cdss.load_vector_store(metadata_path)
            
            # ✅ FIX: The add_chunks method now handles extending the chunks list internally
            # No need to manually manage chunks here
            cdss.vector_store.add_chunks(new_chunks, new_embeddings)
            step_time = time.time() - step_start
            print(f"   ✅ Total chunks now: {len(cdss.vector_store.chunks)}")
            print(f"   ⏱️  Step 6 completed in {step_time:.2f} seconds")
        
        processing_jobs[job_id]["progress"] = "Storing in MongoDB Atlas..."
        
        # Save metadata
        metadata_path = f"data/user_metadata/{user_id}"
        os.makedirs(metadata_path, exist_ok=True)
        cdss.save_vector_store(metadata_path)
        
        # Increment user's PDF count
        increment_user_pdf_count(user_id)
        
        # Get updated counts
        can_upload, current, remaining = check_user_pdf_limit(user_id)
        
        # Verify data in MongoDB
        doc_count = cdss.vector_store.collection.count_documents({"dummy": {"$ne": True}})
        print(f"\n📊 Verification:")
        print(f"   Total documents in MongoDB: {doc_count}")
        
        # Check source distribution
        from pymongo import MongoClient
        temp_client = MongoClient(config.MONGODB_CONNECTION_STRING)
        temp_collection = temp_client[config.MONGODB_DATABASE][user_collection]
        
        pipeline = [
            {"$match": {"dummy": {"$ne": True}}},
            {"$group": {"_id": "$metadata.source", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}}
        ]
        
        source_stats = list(temp_collection.aggregate(pipeline))
        print(f"   📊 Source Distribution:")
        for stat in source_stats:
            source = stat['_id'] or 'null'
            count = stat['count']
            print(f"      - {source}: {count} chunks")
        
        temp_client.close()
        
        processing_jobs[job_id]["status"] = "completed"
        processing_jobs[job_id]["message"] = f"PDF processed successfully for {user_name}!"
        processing_jobs[job_id]["progress"] = "Complete"
        processing_jobs[job_id]["pdfs_uploaded"] = current
        processing_jobs[job_id]["remaining_pdfs"] = remaining
        processing_jobs[job_id]["chunks_processed"] = len(cdss.vector_store.chunks) if hasattr(cdss.vector_store, 'chunks') else 0
        processing_jobs[job_id]["documents_in_db"] = doc_count
        
    except Exception as e:
        processing_jobs[job_id]["status"] = "failed"
        processing_jobs[job_id]["error"] = str(e)
        processing_jobs[job_id]["message"] = f"Processing failed: {str(e)}"
        print(f"❌ Error in background processing: {e}")
        traceback.print_exc()
    finally:
        if os.path.exists(pdf_path):
            try:
                os.remove(pdf_path)
                print(f"🗑️ Cleaned up temporary file: {pdf_path}")
            except Exception as e:
                print(f"⚠️ Warning: Could not delete temporary file: {e}")

def process_multiple_pdfs_background(job_id: str, pdf_paths: List[str], user_id: str, user_name: str):
    """
    Background task to process multiple PDFs uploaded together
    FIXED: Properly handles chunk list management
    """
    global processing_jobs, user_cdss_instances

    try:
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["progress"] = "Initializing user-specific CDSS..."

        user_collection = get_user_collection_name(user_id)

        if user_id not in user_cdss_instances:
            processing_jobs[job_id]["progress"] = "Creating user vector store..."
            user_config = Config()
            user_config.MONGODB_COLLECTION = user_collection
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"
            user_cdss_instances[user_id] = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )

        cdss = user_cdss_instances[user_id]
        all_chunks = []
        all_embeddings_list = []
        processed_count = 0

        # Check if appending to existing data
        try:
            from pymongo import MongoClient
            temp_client = MongoClient(config.MONGODB_CONNECTION_STRING)
            temp_collection = temp_client[config.MONGODB_DATABASE][user_collection]
            existing_doc_count = temp_collection.count_documents({"dummy": {"$ne": True}})
            temp_client.close()
            is_first_upload = (existing_doc_count == 0)
        except:
            is_first_upload = True
            existing_doc_count = 0

        print(f"\n{'='*70}")
        print(f"Multiple PDF Upload Context:")
        print(f"  Existing chunks: {existing_doc_count}")
        print(f"  Is first upload: {is_first_upload}")
        print(f"{'='*70}\n")

        # Initialize components once
        from processors.pdf_processor import PDFProcessor
        from processors.semantic_chunker import MedicalSemanticChunker
        from processors.entity_extractor import MedicalEntityExtractor, EnhancedChunkProcessor
        from embeddings.medical_embedder import MedicalEmbedder
        
        if not cdss.entity_extractor:
            cdss.entity_extractor = MedicalEntityExtractor(config.MEDICAL_NER_MODEL)
        if not cdss.embedder:
            cdss.embedder = MedicalEmbedder(config.EMBEDDING_MODEL)
        
        chunker = MedicalSemanticChunker(
            chunk_size=512,
            chunk_overlap=100
        )
        chunk_processor = EnhancedChunkProcessor(cdss.entity_extractor)

        # Process each PDF
        for i, pdf_path in enumerate(pdf_paths):
            processing_jobs[job_id]["progress"] = f"Processing PDF {i+1}/{len(pdf_paths)}: {os.path.basename(pdf_path)}..."
            print(f"\n📄 Processing PDF {i+1}/{len(pdf_paths)}: {os.path.basename(pdf_path)}")
            
            try:
                # Extract PDF name
                pdf_filename = os.path.basename(pdf_path)
                pdf_name = re.sub(r'^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}_', '', pdf_filename)
                pdf_name = re.sub(r'^[a-f0-9]{8}_', '', pdf_name)
                print(f"   📖 Source Name: '{pdf_name}'")
                
                # Process with LangChain multi-column extraction
                pdf_processor = PDFProcessor(file_path=pdf_path)
                langchain_documents = pdf_processor.load()
                
                # Convert to text_blocks
                import time
                print(f"\n   📝 Step 1: Converting {len(langchain_documents)} documents to text blocks...")
                step_start = time.time()
                text_blocks = []
                for doc in langchain_documents:
                    text_blocks.append({
                        'page': doc.metadata['page'],
                        'text': doc.page_content,
                        'bbox': (0, 0, 0, 0)
                    })
                step_time = time.time() - step_start
                print(f"   ✅ Converted {len(text_blocks)} text blocks")
                print(f"   ⏱️  Step 1 completed in {step_time:.2f} seconds")
                
                # Extract tables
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
                        if "not a textpage" not in str(e):
                            print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
                    except:
                        pass
                doc.close()
                step_time = time.time() - step_start
                print(f"   ✅ Found {len(tables)} tables")
                print(f"   ⏱️  Step 2 completed in {step_time:.2f} seconds")
                print(f"   ✅ Total: {len(text_blocks)} text blocks + {len(tables)} tables\n")
                
                print(f"   🔄 Step 3: Creating chunks...")
                step_start = time.time()
                chunks = chunker.chunk_text(text_blocks, tables)
                step_time = time.time() - step_start
                print(f"   ⏱️  Step 3 completed in {step_time:.2f} seconds")
                
                print(f"\n   🧬 Step 4: Extracting entities...")
                step_start = time.time()
                processed_chunks = chunk_processor.process_chunks(chunks, source_name=pdf_name)
                step_time = time.time() - step_start
                print(f"   ⏱️  Step 4 completed in {step_time:.2f} seconds")
                
                print(f"\n   🔮 Step 5: Creating embeddings...")
                step_start = time.time()
                embeddings = cdss.embedder.create_embeddings(processed_chunks)
                step_time = time.time() - step_start
                print(f"   ⏱️  Step 5 completed in {step_time:.2f} seconds")
                
                # Verify
                if processed_chunks:
                    print(f"   ✅ {len(processed_chunks)} chunks with source: '{processed_chunks[0].source}'")
                
                all_chunks.extend(processed_chunks)
                all_embeddings_list.append(embeddings)
                processed_count += 1

            except Exception as pdf_error:
                print(f"   ❌ Error: {pdf_error}")
                traceback.print_exc()
                continue
        
        if not all_chunks:
            raise ValueError("No chunks extracted")
        
        # Combine embeddings
        import numpy as np
        combined_embeddings = np.vstack(all_embeddings_list)
        
        # Show distribution
        source_counts = {}
        for chunk in all_chunks:
            source = chunk.source or "null"
            source_counts[source] = source_counts.get(source, 0) + 1
        
        print(f"\n💾 Adding {len(all_chunks)} chunks to MongoDB...")
        print(f"   📊 Source Distribution:")
        for source, count in source_counts.items():
            print(f"      - {source}: {count} chunks")
        
        # Initialize or load vector store
        if not cdss.vector_store:
            if not is_first_upload:
                # Load existing data
                metadata_path = f"data/user_metadata/{user_id}"
                cdss.load_vector_store(metadata_path)
            else:
                # Create new vector store
                from vectorstore.mongodb_store import MongoDBVectorStore
                cdss.vector_store = MongoDBVectorStore(
                    dimension=cdss.embedder.dimension,
                    connection_string=config.MONGODB_CONNECTION_STRING,
                    db_name=config.MONGODB_DATABASE,
                    collection_name=user_collection,
                    index_name=f"{user_id}_vector_index"
                )
        
        # ✅ FIX: add_chunks now handles extending the chunks list internally
        cdss.vector_store.add_chunks(all_chunks, combined_embeddings)
        cdss.vector_store.set_embedding_function(cdss.embedder)
        
        # Save
        metadata_path = f"data/user_metadata/{user_id}"
        os.makedirs(metadata_path, exist_ok=True)
        cdss.save_vector_store(metadata_path)

        # Update counts
        for _ in range(processed_count):
            increment_user_pdf_count(user_id)

        can_upload, current, remaining = check_user_pdf_limit(user_id)
        doc_count = cdss.vector_store.collection.count_documents({"dummy": {"$ne": True}})
        
        print(f"\n📊 Final: {doc_count} documents in collection")

        processing_jobs[job_id]["status"] = "completed"
        processing_jobs[job_id]["message"] = f"Successfully processed {processed_count} PDFs!"
        processing_jobs[job_id]["progress"] = "Complete"
        processing_jobs[job_id]["pdfs_uploaded"] = current
        processing_jobs[job_id]["remaining_pdfs"] = remaining
        processing_jobs[job_id]["chunks_processed"] = len(cdss.vector_store.chunks)
        processing_jobs[job_id]["documents_in_db"] = doc_count

    except Exception as e:
        processing_jobs[job_id]["status"] = "failed"
        processing_jobs[job_id]["error"] = str(e)
        processing_jobs[job_id]["message"] = f"Processing failed: {str(e)}"
        print(f"❌ Error: {e}")
        traceback.print_exc()
    finally:
        for pdf_path in pdf_paths:
            if os.path.exists(pdf_path):
                try:
                    os.remove(pdf_path)
                except:
                    pass

@app.on_event("startup")
async def startup_event():
    global mongodb_client, tracking_db
    
    os.makedirs("data/pdfs", exist_ok=True)
    os.makedirs("data/user_metadata", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    
    print("\n" + "="*70)
    print("🏥 MEDICAL CDSS API - MULTI-USER MONGODB ATLAS EDITION")
    print("="*70)
    
    if not config.GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found")
        return
    
    if not config.USE_MONGODB:
        print("⚠️ USE_MONGODB is false")
        return
    
    try:
        print("📡 Connecting to MongoDB Atlas...")
        mongodb_client = MongoClient(config.MONGODB_CONNECTION_STRING)
        tracking_db = mongodb_client[config.MONGODB_DATABASE]
        
        mongodb_client.admin.command('ping')
        print("✅ MongoDB Atlas connection successful")
        
        tracking_db.users.create_index("unique_user_id", unique=True)
        tracking_db.users.create_index("normalized_name")
        
        print(f"📊 Max PDFs per user: {MAX_PDFS_PER_USER}")
        print("\n" + "="*70)
        print("✅ API READY - Server running on http://0.0.0.0:8000")
        print("📚 Documentation: http://0.0.0.0:8000/docs")
        print("="*70 + "\n")
            
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        traceback.print_exc()

@app.on_event("shutdown")
async def shutdown_event():
    global mongodb_client, user_cdss_instances
    
    for user_id, cdss in user_cdss_instances.items():
        try:
            cdss.close()
        except:
            pass
    
    if mongodb_client:
        mongodb_client.close()
    
    print("\n✅ Closed all connections")

@app.get("/health")
async def health_check():
    mongodb_connected = False
    try:
        mongodb_client.admin.command('ping')
        mongodb_connected = True
    except:
        pass
    
    return {
        "status": "healthy",
        "mongodb_connected": mongodb_connected,
        "api_key_configured": bool(config.GEMINI_API_KEY),
        "max_pdfs_per_user": MAX_PDFS_PER_USER,
        "active_users": len(user_cdss_instances),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/register_user", tags=["User Management"])
async def register_user(user_name: str = Form(...)):
    """
    Register a new user and get a unique user ID.
    
    IMPORTANT: Each registration creates a NEW user, even with duplicate names.
    Save the returned unique_user_id - you'll need it for all operations.
    
    Example: Two users named "Dr. Smith" will get different IDs:
    - dr_smith_a1b2c3d4
    - dr_smith_e5f6g7h8
    """
    print(f"\n{'='*70}")
    print(f"📥 REGISTER_USER endpoint called")
    print(f"   Received user_name: '{user_name}'")
    print(f"{'='*70}")
    
    try:
        user_id, is_new = get_or_create_user_id(user_name)
        return {
            "unique_user_id": user_id,
            "is_new_user": is_new,
            "message": f"User registered successfully. Save your unique_user_id: {user_id}"
        }
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/user_info/{unique_user_id}", tags=["User Management"])
async def get_user_info(unique_user_id: str):
    try:
        user_data = tracking_db.users.find_one({"unique_user_id": unique_user_id})
        if not user_data:
            raise HTTPException(status_code=404, detail=f"User {unique_user_id} not found")
        
        return UserInfo(
            unique_user_id=user_data["unique_user_id"],
            user_name=user_data["user_name"],
            pdfs_uploaded=user_data.get("pdfs_uploaded", 0),
            remaining_pdfs=MAX_PDFS_PER_USER - user_data.get("pdfs_uploaded", 0),
            created_at=user_data["created_at"],
            last_updated=user_data["last_updated"]
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/pdf", tags=["Ingestion"])
async def ingest_pdf(
    file: List[UploadFile] = File(...),
    unique_user_id: str = Form(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload single or multiple PDFs - unified endpoint
    
    IMPORTANT: Use the unique_user_id you received from /register_user
    Supports both single file and multiple files in one request
    """
    try:
        # Verify user exists
        user_data = tracking_db.users.find_one({"unique_user_id": unique_user_id})
        if not user_data:
            raise HTTPException(
                status_code=404,
                detail=f"User ID '{unique_user_id}' not found. Please register first using POST /register_user"
            )
        
        user_id = unique_user_id
        user_name = user_data["user_name"]
        
        can_upload, current_count, remaining = check_user_pdf_limit(user_id)
        
        # Handle both single file and multiple files
        files = file if isinstance(file, list) else [file]
        
        # Debug logging
        print(f"📥 Received {len(files)} file(s)")
        for i, f in enumerate(files):
            print(f"   File {i+1}: {f.filename}")
        
        if len(files) > remaining:
            raise HTTPException(
                status_code=403,
                detail=f"Cannot upload {len(files)} PDFs. Only {remaining} slots remaining (max {MAX_PDFS_PER_USER} total)."
            )
        
        if len(files) == 0:
            raise HTTPException(status_code=400, detail="No files provided")
        
        # Process all files
        pdf_paths = []
        uploaded_files = []
        
        for f in files:
            if not f.filename.endswith('.pdf'):
                continue
            
            unique_filename = f"{uuid.uuid4()}_{f.filename}"
            pdf_path = f"data/pdfs/{unique_filename}"
            
            with open(pdf_path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            
            file_size = os.path.getsize(pdf_path)
            if file_size > 500 * 1024 * 1024:
                os.remove(pdf_path)
                continue
            
            pdf_paths.append(pdf_path)
            uploaded_files.append({
                "filename": f.filename,
                "file_size_bytes": file_size
            })
        
        if len(pdf_paths) == 0:
            raise HTTPException(status_code=400, detail="No valid PDFs uploaded")
        
        job_id = str(uuid.uuid4())
        
        processing_jobs[job_id] = {
            "status": "queued",
            "message": f"PDF upload successful for '{user_name}'",
            "files_count": len(pdf_paths),
            "user_name": user_name,
            "unique_user_id": user_id,
            "timestamp": datetime.now().isoformat()
        }
        
        # Use appropriate background task based on number of files
        if len(pdf_paths) == 1:
            background_tasks.add_task(process_pdf_background, job_id, pdf_paths[0], user_id, user_name)
        else:
            background_tasks.add_task(process_multiple_pdfs_background, job_id, pdf_paths, user_id, user_name)
        
        return JSONResponse(
            status_code=202,
            content={
                "message": f"Successfully uploaded {len(pdf_paths)} PDF(s). Processing started.",
                "job_id": job_id,
                "unique_user_id": user_id,
                "user_name": user_name,
                "files_uploaded": len(pdf_paths),
                "uploaded_files": uploaded_files,
                "pdfs_before_upload": current_count,
                "pdfs_after_upload": current_count + len(pdf_paths),
                "remaining_pdfs": remaining - len(pdf_paths),
                "max_pdfs_allowed": MAX_PDFS_PER_USER,
                "status_check_url": f"/ingest/status/{job_id}",
                "timestamp": datetime.now().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/pdfs", tags=["Ingestion"], deprecated=True)
async def ingest_multiple_pdfs(
    files: List[UploadFile] = File(...),
    unique_user_id: str = Form(...),
    background_tasks: BackgroundTasks = None
):
    """
    DEPRECATED: Use /ingest/pdf instead (supports both single and multiple files)
    
    This endpoint redirects to /ingest/pdf for backward compatibility
    """
    # Simply redirect to the unified endpoint
    return await ingest_pdf(files, unique_user_id, background_tasks)

@app.get("/ingest/status/{job_id}", tags=["Ingestion"])
async def check_job_status(job_id: str):
    """Check the status of a PDF processing job"""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail=f"Job ID '{job_id}' not found")
    
    job_info = processing_jobs[job_id]
    
    return JobStatus(
        job_id=job_id,
        status=job_info["status"],
        message=job_info["message"],
        progress=job_info.get("progress"),
        error=job_info.get("error"),
        timestamp=job_info["timestamp"]
    )

@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_system(request: QueryRequest):
    """Query the Medical CDSS system"""
    try:
        user_id = request.unique_user_id
        
        user_data = tracking_db.users.find_one({"unique_user_id": user_id})
        if not user_data:
            raise HTTPException(
                status_code=404, 
                detail=f"User ID '{user_id}' not found. Please register first."
            )
        
        if user_data.get("pdfs_uploaded", 0) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"User '{user_data['user_name']}' has not uploaded any PDFs yet."
            )
        
        if user_id not in user_cdss_instances:
            print(f"📂 Loading CDSS instance for user: {user_data['user_name']} ({user_id})")
            
            user_config = Config()
            user_config.MONGODB_COLLECTION = get_user_collection_name(user_id)
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"
            
            cdss = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )
            
            metadata_path = f"data/user_metadata/{user_id}"
            
            try:
                cdss.load_vector_store(metadata_path)
                
                if not hasattr(cdss.vector_store, 'chunks') or len(cdss.vector_store.chunks) == 0:
                    raise ValueError("No chunks loaded from vector store")
                
                print(f"✅ Loaded {len(cdss.vector_store.chunks)} chunks for user {user_id}")
                
            except Exception as load_error:
                print(f"❌ Error loading vector store: {load_error}")
                traceback.print_exc()
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to load vector store. Please try re-uploading your PDF."
                )
            
            user_cdss_instances[user_id] = cdss
        
        cdss = user_cdss_instances[user_id]
        
        if not cdss.vector_store:
            raise HTTPException(
                status_code=500,
                detail="Vector store not initialized. Please re-upload your PDF."
            )
        
        if not hasattr(cdss.vector_store, 'chunks') or len(cdss.vector_store.chunks) == 0:
            raise HTTPException(
                status_code=500,
                detail="No documents found in vector store. Please re-upload your PDF."
            )
        
        print(f"\n{'='*70}")
        print(f"🔍 NEW QUERY - User: {user_data['user_name']} ({user_id})")
        print(f"{'='*70}")
        print(f"Query: {request.query}")
        print(f"Available chunks: {len(cdss.vector_store.chunks)}")
        
        result = cdss.query(request.query, top_k=request.top_k)
        result['timestamp'] = datetime.now().isoformat()
        
        print(f"✅ Query processed successfully")
        print(f"   Retrieved chunks: {result.get('retrieved_chunks', 0)}")
        print(f"{'='*70}\n")
        
        return QueryResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error processing query: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail=f"Query processing failed: {str(e)}"
        )

@app.delete("/user/{unique_user_id}", tags=["User Management"])
async def delete_user(unique_user_id: str):
    """Delete a user and all their data"""
    try:
        user_data = tracking_db.users.find_one({"unique_user_id": unique_user_id})
        if not user_data:
            raise HTTPException(status_code=404, detail=f"User {unique_user_id} not found")
        
        if unique_user_id in user_cdss_instances:
            try:
                user_cdss_instances[unique_user_id].close()
            except:
                pass
            del user_cdss_instances[unique_user_id]
        
        collection_name = get_user_collection_name(unique_user_id)
        tracking_db[collection_name].drop()
        
        tracking_db.users.delete_one({"unique_user_id": unique_user_id})
        
        metadata_path = f"data/user_metadata/{unique_user_id}"
        if os.path.exists(metadata_path):
            shutil.rmtree(metadata_path)
        
        return {
            "message": f"User {user_data['user_name']} deleted successfully",
            "unique_user_id": unique_user_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error deleting user: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", tags=["System"])
async def root():
    """API root endpoint"""
    return {
        "name": "Medical CDSS RAG API - Multi-User",
        "version": "4.3.0",
        "status": "running",
        "features": {
            "multi_user_support": True,
            "max_pdfs_per_user": MAX_PDFS_PER_USER,
            "mongodb_atlas": True,
            "entity_extraction": True,
            "hybrid_search": True,
            "source_tracking": True,
            "sequential_uploads": True,
            "multi_pdf_search": True
        },
        "workflow": {
            "step_1": "POST /register_user with user_name → Get unique_user_id (SAVE THIS!)",
            "step_2": "POST /ingest/pdf with unique_user_id + file → Upload PDF",
            "step_2_alt": "POST /ingest/pdfs with unique_user_id + files → Upload multiple PDFs",
            "step_3": "GET /ingest/status/{job_id} → Check processing status",
            "step_4": "POST /query with unique_user_id + query → Search your documents"
        },
        "important_notes": {
            "user_identification": "Always use unique_user_id (not user_name) for all operations after registration",
            "duplicate_names": "Multiple users can have the same name - each gets a unique ID",
            "save_your_id": "Save your unique_user_id - you'll need it for all operations"
        },
        "documentation": "/docs"
    }

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disabled to prevent interrupting long PDF processing
        log_level="info"
    )