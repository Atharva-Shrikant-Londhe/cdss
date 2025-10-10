"""
Main entry point for Medical CDSS
"""

import json
from config import Config
from cdss.medical_cdss import MedicalCDSS

def main():
    # Load configuration
    config = Config()
    
    # Initialize CDSS
    cdss = MedicalCDSS(gemini_api_key=config.GEMINI_API_KEY, config=config)
    
    # Ingest PDF
    pdf_path = "data/pdfs/medical_document.pdf"
    cdss.ingest_pdf(pdf_path)
    
    # Save vector store for future use
    cdss.save_vector_store()
    
    # Query the system
    query = "Patient presents with fever, cough, and difficulty breathing"
    result = cdss.query(query)
    
    # Display results
    print("\n" + "="*50)
    print("CLINICAL DECISION SUPPORT RESULTS")
    print("="*50)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()