"""
FastAPI REST API for Medical CDSS RAG System with MongoDB Atlas
Version: 4.1 - Multi-User Support with PDF Limits (FIXED)
File: api.py
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
import shutil
from pathlib import Path
import uvicorn
from datetime import datetime
import uuid
import traceback
from pymongo import MongoClient

from config import Config
from cdss.medical_cdss import MedicalCDSS

app = FastAPI(
    title="Medical CDSS RAG API - Multi-User MongoDB Atlas",
    description="Clinical Decision Support System with Multi-User Support and MongoDB Atlas",
    version="4.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = Config()
processing_jobs = {}
user_cdss_instances = {}  # Store CDSS instances per user

# MongoDB client for tracking user documents
mongodb_client = None
tracking_db = None

# Constants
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
    Get existing user ID or create a new one
    Returns: (user_id, is_new_user)
    """
    # Normalize username
    normalized_name = user_name.strip().replace(" ", "_").lower()
    
    # Check if user already exists
    existing_user = tracking_db.users.find_one({"normalized_name": normalized_name})
    
    if existing_user:
        return existing_user["unique_user_id"], False
    
    # Create new user ID
    unique_id = f"{normalized_name}_{str(uuid.uuid4())[:8]}"
    
    # Store user info
    tracking_db.users.insert_one({
        "unique_user_id": unique_id,
        "user_name": user_name,
        "normalized_name": normalized_name,
        "pdfs_uploaded": 0,
        "created_at": datetime.now().isoformat(),
        "last_updated": datetime.now().isoformat()
    })
    
    return unique_id, True

def check_user_pdf_limit(user_id: str) -> tuple:
    """
    Check if user can upload more PDFs
    Returns: (can_upload, current_count, remaining)
    """
    user_data = tracking_db.users.find_one({"unique_user_id": user_id})
    
    if not user_data:
        raise ValueError(f"User ID {user_id} not found")
    
    current_count = user_data.get("pdfs_uploaded", 0)
    remaining = MAX_PDFS_PER_USER - current_count
    can_upload = current_count < MAX_PDFS_PER_USER
    
    return can_upload, current_count, remaining

def increment_user_pdf_count(user_id: str):
    """Increment the PDF count for a user"""
    tracking_db.users.update_one(
        {"unique_user_id": user_id},
        {
            "$inc": {"pdfs_uploaded": 1},
            "$set": {"last_updated": datetime.now().isoformat()}
        }
    )

def get_user_collection_name(user_id: str) -> str:
    """Generate MongoDB collection name for a user"""
    return f"user_{user_id}"

def process_multiple_pdfs_background(job_id: str, pdf_paths: List[str], user_id: str, user_name: str):
    """Background task to process multiple PDFs for a specific user"""
    global processing_jobs, user_cdss_instances

    try:
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["progress"] = "Initializing user-specific CDSS..."

        # Create user-specific collection name
        user_collection = get_user_collection_name(user_id)

        # Initialize CDSS instance for this user if not exists
        if user_id not in user_cdss_instances:
            processing_jobs[job_id]["progress"] = "Creating user vector store..."

            # Create user-specific config
            user_config = Config()
            user_config.MONGODB_COLLECTION = user_collection
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"

            user_cdss_instances[user_id] = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )

        cdss = user_cdss_instances[user_id]

        total_chunks = 0

        # Process each PDF sequentially
        for i, pdf_path in enumerate(pdf_paths):
            processing_jobs[job_id]["progress"] = f"Processing PDF {i+1}/{len(pdf_paths)}: {os.path.basename(pdf_path)}..."
            
            print(f"\n🔄 Processing PDF {i+1}/{len(pdf_paths)}: {os.path.basename(pdf_path)}")
            
            try:
                # Create a fresh CDSS instance for each PDF to avoid conflicts
                temp_cdss = MedicalCDSS(
                    gemini_api_key=config.GEMINI_API_KEY,
                    config=cdss.config
                )

                print(f"   📖 Starting ingestion for: {os.path.basename(pdf_path)}")
                # Process the PDF
                temp_cdss.ingest_pdf(pdf_path)

                # Add the chunks and embeddings to the main CDSS instance
                if temp_cdss.vector_store and hasattr(temp_cdss.vector_store, 'chunks'):
                    # Get chunks and embeddings from temp instance
                    temp_chunks = temp_cdss.vector_store.chunks
                    temp_embeddings = temp_cdss.embedder.embeddings

                    print(f"   ✅ Extracted {len(temp_chunks)} chunks from {os.path.basename(pdf_path)}")

                    # Add to main instance (if it exists)
                    if cdss.vector_store:
                        # Merge chunks
                        existing_chunks = getattr(cdss.vector_store, 'chunks', [])
                        merged_chunks = existing_chunks + temp_chunks

                        # Recreate embeddings for all chunks
                        all_texts = [chunk.text for chunk in merged_chunks]
                        cdss.embedder = temp_cdss.embedder
                        merged_embeddings = cdss.embedder.create_embeddings_from_texts(all_texts)

                        # Update main vector store
                        cdss.vector_store.chunks = merged_chunks
                        cdss.vector_store.embeddings = merged_embeddings

                        # Re-add to MongoDB with merged data
                        if hasattr(cdss.vector_store, 'add_chunks'):
                            cdss.vector_store.add_chunks(merged_chunks, merged_embeddings)

                        total_chunks = len(merged_chunks)
                        print(f"   📊 Total chunks now: {total_chunks} (merged from all PDFs)")
                    else:
                        # Initialize main vector store with first PDF
                        cdss.vector_store = temp_cdss.vector_store
                        cdss.embedder = temp_cdss.embedder
                        total_chunks = len(temp_chunks)

                # Clean up temp instance
                if hasattr(temp_cdss, 'close'):
                    temp_cdss.close()

                print(f"✅ Completed PDF {i+1}/{len(pdf_paths)}: {len(temp_chunks) if 'temp_chunks' in locals() else 0} chunks")

            except Exception as pdf_error:
                print(f"❌ Error processing PDF {pdf_path}: {pdf_error}")
                # Continue with other PDFs even if one fails
                continue

        # Save final metadata
        metadata_path = f"data/user_metadata/{user_id}"
        os.makedirs(metadata_path, exist_ok=True)
        cdss.save_vector_store(metadata_path)

        # Update PDF count for all processed PDFs
        for _ in range(len(pdf_paths)):
            increment_user_pdf_count(user_id)

        # Get updated counts
        can_upload, current, remaining = check_user_pdf_limit(user_id)

        # Verify data was saved
        doc_count = cdss.vector_store.collection.count_documents({"_dummy": {"$ne": True}})
        print(f"📊 Final: {doc_count} documents in collection {user_collection}")
        print(f"📈 Summary: Processed {len(pdf_paths)} PDFs → {total_chunks} chunks → {doc_count} documents in MongoDB")

        processing_jobs[job_id]["status"] = "completed"
        processing_jobs[job_id]["message"] = f"Successfully processed {len(pdf_paths)} PDFs for {user_name}!"
        processing_jobs[job_id]["progress"] = "Complete"
        processing_jobs[job_id]["pdfs_uploaded"] = current
        processing_jobs[job_id]["remaining_pdfs"] = remaining
        processing_jobs[job_id]["chunks_processed"] = total_chunks
        processing_jobs[job_id]["documents_in_db"] = doc_count

    except Exception as e:
        processing_jobs[job_id]["status"] = "failed"
        processing_jobs[job_id]["error"] = str(e)
        processing_jobs[job_id]["message"] = f"Processing failed: {str(e)}"
        print(f"❌ Error in background processing: {e}")
        traceback.print_exc()
    finally:
        # Clean up temporary files
        for pdf_path in pdf_paths:
            if os.path.exists(pdf_path):
                try:
                    os.remove(pdf_path)
                    print(f"🗑️ Cleaned up temporary file: {pdf_path}")
                except Exception as e:
                    print(f"⚠️ Warning: Could not delete temporary file: {e}")
def process_pdf_background(job_id: str, pdf_path: str, user_id: str, user_name: str):
    """Background task to process PDF for a specific user"""
    global processing_jobs, user_cdss_instances

    try:
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["progress"] = "Initializing user-specific CDSS..."
        
        # Create user-specific collection name
        user_collection = get_user_collection_name(user_id)
        
        # Initialize CDSS instance for this user if not exists
        if user_id not in user_cdss_instances:
            processing_jobs[job_id]["progress"] = "Creating user vector store..."
            
            # Create user-specific config
            user_config = Config()
            user_config.MONGODB_COLLECTION = user_collection
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"
            
            user_cdss_instances[user_id] = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )
        
        cdss = user_cdss_instances[user_id]
        
        processing_jobs[job_id]["progress"] = "Extracting text and entities from PDF..."
        cdss.ingest_pdf(pdf_path)
        
        processing_jobs[job_id]["progress"] = "Storing in MongoDB Atlas..."
        
        # Save metadata
        metadata_path = f"data/user_metadata/{user_id}"
        os.makedirs(metadata_path, exist_ok=True)
        cdss.save_vector_store(metadata_path)
        
        # Increment user's PDF count
        increment_user_pdf_count(user_id)
        
        # Get updated counts
        can_upload, current, remaining = check_user_pdf_limit(user_id)
        
        # Verify data was saved
        doc_count = cdss.vector_store.collection.count_documents({"_dummy": {"$ne": True}})
        print(f"📊 Verified: {doc_count} documents in collection {user_collection}")
        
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

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    global mongodb_client, tracking_db
    
    # Create necessary directories
    os.makedirs("data/pdfs", exist_ok=True)
    os.makedirs("data/user_metadata", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    
    print("\n" + "="*70)
    print("🏥 MEDICAL CDSS API - MULTI-USER MONGODB ATLAS EDITION")
    print("="*70)
    
    if not config.GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found in environment")
        return
    
    if not config.USE_MONGODB:
        print("⚠️ USE_MONGODB is false. This version requires MongoDB Atlas.")
        return
    
    try:
        # Initialize tracking database
        print("📡 Connecting to MongoDB Atlas for user tracking...")
        mongodb_client = MongoClient(config.MONGODB_CONNECTION_STRING)
        tracking_db = mongodb_client[config.MONGODB_DATABASE]
        
        # Test connection
        mongodb_client.admin.command('ping')
        print("✅ MongoDB Atlas connection successful")
        
        # Create indexes for user tracking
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
    """Cleanup on shutdown"""
    global mongodb_client, user_cdss_instances
    
    # Close all user CDSS instances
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
    """Check API health and MongoDB connection status"""
    mongodb_connected = False
    
    try:
        mongodb_client.admin.command('ping')
        mongodb_connected = True
    except:
        mongodb_connected = False
    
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
    Register a new user or get existing user ID
    Returns only unique_user_id to be used for all subsequent operations
    """
    try:
        user_id, is_new = get_or_create_user_id(user_name)
        
        return {
            "unique_user_id": user_id,
            "is_new_user": is_new,
            "message": f"User {'registered' if is_new else 'found'} successfully"
        }
        
    except Exception as e:
        print(f"❌ Error in user registration: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/user_info/{unique_user_id}", tags=["User Management"])
async def get_user_info(unique_user_id: str):
    """Get information about a specific user"""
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
        print(f"❌ Error getting user info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/pdf", tags=["Ingestion"])
async def ingest_pdf(
    file: UploadFile = File(...),
    user_name: str = Form(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and process a single medical PDF document for a specific user
    Maximum 3 PDFs per user allowed
    """
    try:
        # Get or create user ID - THIS WAS MISSING!
        user_id, is_new = get_or_create_user_id(user_name)
        
        # Check PDF limit
        can_upload, current_count, remaining = check_user_pdf_limit(user_id)
        
        if not can_upload:
            raise HTTPException(
                status_code=403,
                detail=f"PDF limit reached. User '{user_name}' has already uploaded {MAX_PDFS_PER_USER} PDFs. Maximum allowed is {MAX_PDFS_PER_USER}."
            )
        
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Save file
        unique_filename = f"{uuid.uuid4()}_{file.filename}"
        pdf_path = f"data/pdfs/{unique_filename}"
        
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        file_size = os.path.getsize(pdf_path)
        if file_size > 500 * 1024 * 1024:
            os.remove(pdf_path)
            raise HTTPException(status_code=400, detail="File too large. Maximum size is 500MB")
        
        # Create job
        job_id = str(uuid.uuid4())
        
        processing_jobs[job_id] = {
            "status": "queued",
            "message": f"PDF upload successful for user '{user_name}'",
            "filename": file.filename,
            "file_size_bytes": file_size,
            "user_name": user_name,
            "unique_user_id": user_id,
            "current_pdf_count": current_count,
            "remaining_pdfs": remaining - 1,  # After this upload
            "timestamp": datetime.now().isoformat()
        }
        
        # Start background processing
        background_tasks.add_task(process_pdf_background, job_id, pdf_path, user_id, user_name)
        
        return JSONResponse(
            status_code=202,
            content={
                "message": f"PDF upload successful for '{user_name}'. Processing started.",
                "job_id": job_id,
                "unique_user_id": user_id,
                "is_new_user": is_new,
                "filename": file.filename,
                "file_size_bytes": file_size,
                "pdfs_before_upload": current_count,
                "pdfs_after_upload": current_count + 1,
                "remaining_pdfs": remaining - 1,
                "max_pdfs_allowed": MAX_PDFS_PER_USER,
                "status_check_url": f"/ingest/status/{job_id}",
                "timestamp": datetime.now().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error in PDF upload: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/pdfs", tags=["Ingestion"])
async def ingest_multiple_pdfs(
    files: List[UploadFile] = File(...),
    user_name: str = Form(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and process multiple medical PDF documents for a specific user
    Maximum 3 PDFs per user allowed (total across all uploads)
    """
    try:
        # Get or create user ID
        user_id, is_new = get_or_create_user_id(user_name)
        
        # Check PDF limit
        can_upload, current_count, remaining = check_user_pdf_limit(user_id)
        
        # Check if user can upload all files
        if len(files) > remaining:
            raise HTTPException(
                status_code=403,
                detail=f"Cannot upload {len(files)} PDFs. User '{user_name}' has {current_count} PDFs uploaded. Only {remaining} slots remaining (max {MAX_PDFS_PER_USER})."
            )
        
        if len(files) == 0:
            raise HTTPException(status_code=400, detail="No files provided")
        
        # Start background processing for all PDFs together
        pdf_paths = []
        uploaded_files = []
        failed_files = []
        
        for file in files:
            try:
                if not file.filename.endswith('.pdf'):
                    failed_files.append({
                        "filename": file.filename,
                        "error": "Not a PDF file"
                    })
                    continue
                
                # Save file
                unique_filename = f"{uuid.uuid4()}_{file.filename}"
                pdf_path = f"data/pdfs/{unique_filename}"
                
                with open(pdf_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                file_size = os.path.getsize(pdf_path)
                if file_size > 500 * 1024 * 1024:
                    os.remove(pdf_path)
                    failed_files.append({
                        "filename": file.filename,
                        "error": "File too large (max 500MB)"
                    })
                    continue
                
                pdf_paths.append(pdf_path)
                uploaded_files.append({
                    "filename": file.filename,
                    "file_size_bytes": file_size
                })
                
            except Exception as file_error:
                failed_files.append({
                    "filename": file.filename,
                    "error": str(file_error)
                })
                print(f"❌ Error processing file {file.filename}: {file_error}")
        
        # Check if any files were successfully processed
        if len(pdf_paths) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"No files could be processed. Errors: {failed_files}"
            )
        
        # Create single job for all PDFs
        job_id = str(uuid.uuid4())
        
        processing_jobs[job_id] = {
            "status": "queued",
            "message": f"Multiple PDF upload successful for user '{user_name}'",
            "user_name": user_name,
            "unique_user_id": user_id,
            "files_count": len(pdf_paths),
            "timestamp": datetime.now().isoformat()
        }
        
        # Start background processing for all PDFs together
        background_tasks.add_task(process_multiple_pdfs_background, job_id, pdf_paths, user_id, user_name)
        
        # Add debug logging
        print(f"📤 Multiple PDF upload initiated: {len(pdf_paths)} files for user '{user_name}'")
        for i, path in enumerate(pdf_paths):
            print(f"   📄 File {i+1}: {os.path.basename(path)}")
        
        return JSONResponse(
            status_code=202,
            content={
                "message": f"Successfully uploaded {len(pdf_paths)} PDFs for '{user_name}'. Processing started.",
                "unique_user_id": user_id,
                "is_new_user": is_new,
                "files_uploaded": len(pdf_paths),
                "uploaded_files": uploaded_files,
                "job_id": job_id,
                "pdfs_before_upload": current_count,
                "pdfs_after_processing": current_count + len(pdf_paths),
                "remaining_pdfs": remaining - len(pdf_paths),
                "max_pdfs_allowed": MAX_PDFS_PER_USER,
                "status_check_url": f"/ingest/status/{job_id}",
                "timestamp": datetime.now().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error in multiple PDF upload: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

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
    """
    Query the Medical CDSS system for a specific user
    User must have uploaded PDFs first
    """
    try:
        user_id = request.unique_user_id
        
        # Check if user exists
        user_data = tracking_db.users.find_one({"unique_user_id": user_id})
        if not user_data:
            raise HTTPException(
                status_code=404, 
                detail=f"User ID '{user_id}' not found. Please register first using POST /register_user"
            )
        
        # Check if user has any PDFs
        if user_data.get("pdfs_uploaded", 0) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"User '{user_data['user_name']}' has not uploaded any PDFs yet. Please upload a PDF first using POST /ingest/pdf"
            )
        
        # Get or initialize user's CDSS instance
        if user_id not in user_cdss_instances:
            print(f"🔄 Loading CDSS instance for user: {user_data['user_name']} ({user_id})")
            
            # Create user-specific config
            user_config = Config()
            user_config.MONGODB_COLLECTION = get_user_collection_name(user_id)
            user_config.MONGODB_INDEX_NAME = f"{user_id}_vector_index"
            
            # Initialize CDSS
            cdss = MedicalCDSS(
                gemini_api_key=config.GEMINI_API_KEY,
                config=user_config
            )
            
            # Load vector store from MongoDB
            metadata_path = f"data/user_metadata/{user_id}"
            
            try:
                cdss.load_vector_store(metadata_path)
                
                # Verify chunks were loaded
                if not hasattr(cdss.vector_store, 'chunks') or len(cdss.vector_store.chunks) == 0:
                    raise ValueError("No chunks loaded from vector store")
                
                print(f"✅ Loaded {len(cdss.vector_store.chunks)} chunks for user {user_id}")
                
            except Exception as load_error:
                print(f"❌ Error loading vector store: {load_error}")
                traceback.print_exc()
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to load vector store. Error: {str(load_error)}. Please try re-uploading your PDF."
                )
            
            # Store the instance
            user_cdss_instances[user_id] = cdss
        
        cdss = user_cdss_instances[user_id]
        
        # Final verification before querying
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
        
        # Execute query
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
    """Delete a user and all their data (for testing purposes)"""
    try:
        # Check if user exists
        user_data = tracking_db.users.find_one({"unique_user_id": unique_user_id})
        if not user_data:
            raise HTTPException(status_code=404, detail=f"User {unique_user_id} not found")
        
        # Remove from active instances
        if unique_user_id in user_cdss_instances:
            try:
                user_cdss_instances[unique_user_id].close()
            except:
                pass
            del user_cdss_instances[unique_user_id]
        
        # Delete user collection
        collection_name = get_user_collection_name(unique_user_id)
        tracking_db[collection_name].drop()
        
        # Delete user from tracking
        tracking_db.users.delete_one({"unique_user_id": unique_user_id})
        
        # Delete metadata files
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
        "version": "4.1.0",
        "status": "running",
        "features": {
            "multi_user_support": True,
            "max_pdfs_per_user": MAX_PDFS_PER_USER,
            "mongodb_atlas": True,
            "entity_extraction": True,
            "hybrid_search": True
        },
        "workflow": {
            "step_1": "POST /register_user - Register or get user ID",
            "step_2": "POST /ingest/pdf - Upload single PDF (max 3 per user)",
            "step_2_alt": "POST /ingest/pdfs - Upload multiple PDFs (max 3 per user total)",
            "step_3": "GET /ingest/status/{job_id} - Check processing status",
            "step_4": "POST /query - Query your documents"
        },
        "documentation": "/docs"
    }

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )