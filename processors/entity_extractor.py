# ============================================
# FILE: processors/entity_extractor.py
# ============================================
"""
Medical entity extraction using Hugging Face Medical-NER model with fallback
"""

import os
import re
from typing import List, Dict
import warnings

class MedicalEntityExtractor:
    """Extracts medical entities using Medical-NER transformer model"""
    
    def __init__(self, model_name: str = "blaze999/Medical-NER"):
        """Initialize with Medical-NER model"""
        self.nlp = None
        self.use_fallback = False
        self.use_transformer = False
        
        # Try to load transformer-based Medical-NER model
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            from transformers import pipeline
            
            print(f"Loading Medical-NER model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForTokenClassification.from_pretrained(model_name)
            self.ner_pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy="simple"
            )
            self.use_transformer = True
            print(f"✓ Successfully loaded Medical-NER model: {model_name}")
            
        except Exception as e:
            print(f"Could not load Medical-NER model: {e}")
            print("Attempting to load scispaCy as fallback...")
            
            # Try scispaCy as fallback
            try:
                import spacy
                try:
                    self.nlp = spacy.load("en_core_sci_sm")
                    print("✓ Loaded scispaCy model: en_core_sci_sm")
                except OSError:
                    print("scispaCy model not found. Installing...")
                    os.system("pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz")
                    self.nlp = spacy.load("en_core_sci_sm")
                    print("✓ Installed and loaded scispaCy model")
            except Exception as e2:
                warnings.warn(f"Could not load scispaCy: {e2}. Using regex-based extraction.")
                self.use_fallback = True
    
    def extract_entities(self, text: str) -> List[str]:
        """Extract medical entities from text"""
        if self.use_transformer:
            return self._extract_entities_transformer(text)
        elif self.use_fallback:
            return self._extract_entities_fallback(text)
        else:
            return self._extract_entities_spacy(text)
    
    def _extract_entities_transformer(self, text: str) -> List[str]:
        """Extract entities using Medical-NER transformer model"""
        try:
            # Define allowed entity types (matching our metadata structure)
            ALLOWED_ENTITY_TYPES = {
                'AGE', 'SEX', 'BIOLOGICAL_STRUCTURE', 'SIGN_SYMPTOM',
                'DURATION', 'HISTORY', 'FAMILY_HISTORY',
                'DIAGNOSTIC_PROCEDURE', 'DISEASE_DISORDER'
            }
            
            # Truncate text if too long (transformer models have token limits)
            max_length = 512
            if len(text.split()) > max_length:
                words = text.split()[:max_length]
                text = ' '.join(words)
            
            # Run NER pipeline
            ner_results = self.ner_pipeline(text)
            
            entities = []
            for entity in ner_results:
                entity_text = entity['word']
                entity_label = entity['entity_group']
                confidence = entity['score']
                
                # Filter: Only include allowed entity types with reasonable confidence
                if confidence > 0.5 and entity_label in ALLOWED_ENTITY_TYPES:
                    entities.append(f"{entity_text} ({entity_label})")
            
            return list(set(entities))
            
        except Exception as e:
            warnings.warn(f"Error in transformer entity extraction: {e}. Using fallback.")
            return self._extract_entities_fallback(text)
    
    def _extract_entities_spacy(self, text: str) -> List[str]:
        """Extract entities using scispaCy"""
        try:
            doc = self.nlp(text)
            entities = []
            
            # Extract named entities
            for ent in doc.ents:
                entities.append(f"{ent.text} ({ent.label_})")
            
            # Extract noun chunks that might be medical terms
            for chunk in doc.noun_chunks:
                if len(chunk.text.split()) <= 4:
                    entities.append(chunk.text)
            
            return list(set(entities))
        except Exception as e:
            warnings.warn(f"Error in spaCy extraction: {e}. Using fallback.")
            return self._extract_entities_fallback(text)
    
    def _extract_entities_fallback(self, text: str) -> List[str]:
        """Fallback method using regex patterns for medical terms"""
        entities = []
        
        # Common medical patterns
        patterns = {
            'symptoms': r'\b(pain|fever|cough|nausea|vomiting|diarrhea|fatigue|weakness|dizziness|headache|shortness of breath|dyspnea|chest pain|abdominal pain|rash|swelling|bleeding|infection|inflammation)\b',
            'conditions': r'\b(diabetes|hypertension|cancer|asthma|pneumonia|bronchitis|flu|influenza|COVID|tuberculosis|hepatitis|arthritis|stroke|heart attack|myocardial infarction|sepsis|anemia)\b',
            'anatomy': r'\b(heart|lung|liver|kidney|brain|stomach|intestine|pancreas|spleen|chest|abdomen|head|arm|leg|blood|artery|vein|bone|muscle|skin)\b',
            'measurements': r'\b\d+\.?\d*\s*(mg|mcg|g|kg|ml|L|mmHg|bpm|°F|°C|%)\b',
            'medications': r'\b(aspirin|ibuprofen|acetaminophen|metformin|insulin|lisinopril|atorvastatin|amlodipine|omeprazole|levothyroxine|antibiotic|antiviral|analgesic|warfarin|heparin)\b',
            'tests': r'\b(blood test|X-ray|CT scan|MRI|ultrasound|ECG|EKG|biopsy|culture|urinalysis|CBC|complete blood count|chemistry panel|troponin|D-dimer)\b',
        }
        
        for category, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity = f"{match.group()} ({category})"
                entities.append(entity)
        
        # Extract capitalized medical terms
        capitalized = re.finditer(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        for match in capitalized:
            term = match.group()
            if len(term) > 3 and len(term.split()) <= 3:
                entities.append(term)
        
        # Extract vital signs
        vital_patterns = r'(BP|blood pressure|heart rate|HR|temperature|temp|pulse|O2|oxygen|SpO2|glucose|respiratory rate|RR)\s*:?\s*(\d+\.?\d*(?:/\d+)?)'
        vitals = re.finditer(vital_patterns, text, re.IGNORECASE)
        for match in vitals:
            entities.append(f"{match.group(1)}: {match.group(2)}")
        
        return list(set(entities))


class EnhancedChunkProcessor:
    """Combines chunks with extracted entities"""
    
    def __init__(self, entity_extractor: MedicalEntityExtractor):
        self.entity_extractor = entity_extractor
    
    def process_chunks(self, chunks: List[Dict], source_name: str = None) -> List:
        """Process chunks and extract entities
        
        Args:
            chunks: List of chunk dictionaries
            source_name: Name of the source PDF/book (optional)
        """
        from models.data_models import Chunk
        
        total_chunks = len(chunks)
        print(f"   📋 Processing {total_chunks} chunks for entity extraction...")
        
        processed_chunks = []
        for i, chunk_data in enumerate(chunks, 1):
            # Extract entities
            entities = self.entity_extractor.extract_entities(chunk_data['text'])
            
            # Create enhanced text by combining chunk with entities
            # CHANGED: Renamed "Medical Terms:" to "medical_entities_identified:"
            enhanced_text = chunk_data['text']
            if entities:
                entity_str = " | medical_entities_identified: " + ", ".join(entities[:10])
                enhanced_text += entity_str
            
            chunk = Chunk(
                text=enhanced_text,
                entities=entities,
                chunk_id=chunk_data['chunk_id'],
                source_page=chunk_data['page'],
                chunk_type=chunk_data.get('chunk_type', chunk_data.get('type', 'text')),
                source=source_name  # Add source name
            )
            processed_chunks.append(chunk)
            
            # Progress logging every 10 chunks or at the end
            if i % 10 == 0 or i == total_chunks:
                print(f"      ⏳ Processed {i}/{total_chunks} chunks ({i*100//total_chunks}%)")
        
        return processed_chunks
