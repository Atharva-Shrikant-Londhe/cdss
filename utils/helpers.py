"""
Helper utilities for Medical CDSS
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from datetime import datetime


def ensure_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        "data/pdfs",
        "data/vectorstore",
        "output",
        "logs"
    ]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def save_results(results: Dict[str, Any], output_dir: str = "output") -> str:
    """Save query results to JSON file"""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"cdss_results_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    return filepath


def save_summary_report(results: Dict[str, Any], query: str, output_dir: str = "output") -> str:
    """Generate and save a text summary report"""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"cdss_summary_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)
    
    report = f"""MEDICAL CDSS REPORT
{'='*80}
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

PATIENT QUERY:
{query}

{'='*80}
ANALYSIS:
{results.get('query_analysis', 'N/A')}

{'='*80}
TOP DIAGNOSES:
"""
    
    for i, diag in enumerate(results.get('top_diagnoses', []), 1):
        report += f"\n{i}. {diag.get('diagnosis', 'N/A')}\n"
        report += f"   Confidence: {diag.get('confidence', 'N/A')}\n"
        report += f"   Reasoning: {diag.get('reasoning', 'N/A')}\n"
        if 'supporting_evidence' in diag:
            report += f"   Evidence: {diag.get('supporting_evidence', 'N/A')}\n"
    
    report += f"\n{'='*80}\nTOP MEDICATIONS:\n"
    
    for i, med in enumerate(results.get('top_medications', []), 1):
        report += f"\n{i}. {med.get('medication', 'N/A')}\n"
        report += f"   Indication: {med.get('indication', 'N/A')}\n"
        report += f"   Considerations: {med.get('considerations', 'N/A')}\n"
    
    report += f"\n{'='*80}\nTOP LAB TESTS:\n"
    
    for i, test in enumerate(results.get('top_lab_tests', []), 1):
        report += f"\n{i}. {test.get('test', 'N/A')}\n"
        report += f"   Purpose: {test.get('purpose', 'N/A')}\n"
        report += f"   Priority: {test.get('priority', 'N/A')}\n"
        if 'expected_findings' in test:
            report += f"   Expected Findings: {test.get('expected_findings', 'N/A')}\n"
    
    report += f"\n{'='*80}\nCLINICAL NOTES:\n{results.get('clinical_notes', 'N/A')}\n"
    
    report += f"\n{'='*80}\nMETADATA:\n"
    report += f"Chunks Retrieved: {results.get('retrieved_chunks', 0)}\n"
    report += f"Entities Found: {results.get('entities_found', 0)}\n"
    
    with open(filepath, 'w') as f:
        f.write(report)
    
    return filepath


def load_results(filepath: str) -> Dict[str, Any]:
    """Load results from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def export_to_csv(results: Dict[str, Any], output_dir: str = "output") -> str:
    """Export results to CSV format for analysis"""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"cdss_export_{timestamp}.csv"
    filepath = os.path.join(output_dir, filename)
    
    # Flatten results for CSV
    rows = []
    
    # Add diagnoses
    for diag in results.get('top_diagnoses', []):
        rows.append({
            'Type': 'Diagnosis',
            'Name': diag.get('diagnosis', 'N/A'),
            'Confidence/Priority': diag.get('confidence', 'N/A'),
            'Details': diag.get('reasoning', 'N/A')
        })
    
    # Add medications
    for med in results.get('top_medications', []):
        rows.append({
            'Type': 'Medication',
            'Name': med.get('medication', 'N/A'),
            'Confidence/Priority': med.get('indication', 'N/A'),
            'Details': med.get('considerations', 'N/A')
        })
    
    # Add lab tests
    for test in results.get('top_lab_tests', []):
        rows.append({
            'Type': 'Lab Test',
            'Name': test.get('test', 'N/A'),
            'Confidence/Priority': test.get('priority', 'N/A'),
            'Details': test.get('purpose', 'N/A')
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False)
    
    return filepath


def validate_pdf(filepath: str) -> bool:
    """Validate if file is a valid PDF"""
    if not os.path.exists(filepath):
        return False
    
    if not filepath.lower().endswith('.pdf'):
        return False
    
    # Check file size (not too large, not empty)
    file_size = os.path.getsize(filepath)
    if file_size == 0 or file_size > 100 * 1024 * 1024:  # Max 100MB
        return False
    
    return True


def format_entities(entities: List[str], max_display: int = 20) -> str:
    """Format entities list for display"""
    if not entities:
        return "None"
    
    if len(entities) <= max_display:
        return ", ".join(entities)
    
    displayed = ", ".join(entities[:max_display])
    remaining = len(entities) - max_display
    return f"{displayed} ... (+{remaining} more)"


def calculate_confidence_score(confidence: str) -> float:
    """Convert confidence string to numeric score"""
    confidence_map = {
        'high': 0.9,
        'medium': 0.6,
        'low': 0.3
    }
    return confidence_map.get(confidence.lower(), 0.5)


def log_query(query: str, results: Dict[str, Any], log_dir: str = "logs"):
    """Log query and results for auditing"""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"query_log_{timestamp}.json")
    
    log_entry = {
        'timestamp': timestamp,
        'query': query,
        'results': results,
        'metadata': {
            'chunks_retrieved': results.get('retrieved_chunks', 0),
            'entities_found': results.get('entities_found', 0)
        }
    }
    
    with open(log_file, 'w') as f:
        json.dump(log_entry, f, indent=2)


def get_query_statistics(log_dir: str = "logs") -> Dict[str, Any]:
    """Get statistics from query logs"""
    if not os.path.exists(log_dir):
        return {'total_queries': 0, 'average_chunks': 0, 'average_entities': 0}
    
    log_files = [f for f in os.listdir(log_dir) if f.endswith('.json')]
    
    if not log_files:
        return {'total_queries': 0, 'average_chunks': 0, 'average_entities': 0}
    
    total_queries = len(log_files)
    total_chunks = 0
    total_entities = 0
    
    for log_file in log_files:
        try:
            with open(os.path.join(log_dir, log_file), 'r') as f:
                log_data = json.load(f)
                total_chunks += log_data.get('metadata', {}).get('chunks_retrieved', 0)
                total_entities += log_data.get('metadata', {}).get('entities_found', 0)
        except:
            continue
    
    return {
        'total_queries': total_queries,
        'average_chunks': total_chunks / total_queries if total_queries > 0 else 0,
        'average_entities': total_entities / total_queries if total_queries > 0 else 0
    }


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespace
    text = ' '.join(text.split())
    # Remove special characters but keep medical notation
    # Keep: letters, numbers, spaces, basic punctuation, medical symbols
    return text.strip()


def chunk_summary(chunk: Dict[str, Any]) -> str:
    """Create a brief summary of a chunk"""
    text = chunk.get('text', '')
    if len(text) <= 100:
        return text
    return text[:97] + "..."


def format_similarity_score(score: float) -> str:
    """Format similarity score for display"""
    # Convert distance to similarity percentage
    similarity = 1 / (1 + score)
    return f"{similarity:.1%}"
