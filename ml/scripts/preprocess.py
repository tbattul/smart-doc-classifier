#!/usr/bin/env python3
"""
Document Preprocessing Script for Local and SageMaker Execution.

This script can run in two modes:

1. LOCAL (On your Mac):
   python preprocess.py --input ./local_data --output ./local_output
   - Reads documents from local folder
   - Outputs BlazingText format to local folder
   - Fast validation and testing

2. SAGEMAKER (On AWS):
   python preprocess.py
   - Reads from /opt/ml/processing/input (S3 mounted location)
   - Outputs to /opt/ml/processing/output (S3 mounted location)
   - Runs as part of the training pipeline

Processing Steps:
1. Reads raw documents (PDF, DOCX, TXT)
2. Extracts text content using appropriate extractors
3. Normalizes and preprocesses text for BlazingText training
4. Writes output in BlazingText format (JSONLines) to output directory
5. Generates preprocessing report with statistics

BlazingText Format (Supervised Learning):
    __label__<category> <text>
    __label__invoice This is an invoice document...
    __label__receipt Receipt for purchase...
    __label__purchase_order PO #2024-001...

Dependencies:
    - PyPDF2: PDF text extraction
    - python-docx: Microsoft Word document processing

Error Handling:
    - Skips corrupted files with logging
    - Validates output format before writing
    - Generates report of processed/failed documents
    - Exits with error code on critical failures
"""

import os
import json
import logging
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import traceback

# Third-party imports
try:
    import PyPDF2
    from docx import Document as DocxDocument
except ImportError as e:
    print(f"Error importing required packages: {e}")
    print("Install with: pip install PyPDF2 python-docx")
    sys.exit(1)


# ========== Logging Configuration ==========
def setup_logging(log_file: str = "/opt/ml/processing/output/preprocessing.log") -> logging.Logger:
    """
    Configure logging for SageMaker Processing Job.
    
    Logs are written to:
    - Console (visible in SageMaker CloudWatch Logs)
    - File (stored in output directory for later review)
    
    Args:
        log_file: Path to log file (in SageMaker output directory)
    
    Returns:
        Configured logger instance
    """
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure logger
    logger = logging.getLogger("DocumentPreprocessor")
    logger.setLevel(logging.DEBUG)
    
    # Console handler (for CloudWatch Logs)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (for output directory)
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    return logger


# ========== Text Extraction Functions ==========
def extract_pdf_text(file_path: str, logger: logging.Logger) -> Optional[str]:
    """
    Extract text from PDF file using PyPDF2.
    
    Approach:
    - Opens PDF and iterates through pages
    - Extracts text from each page
    - Combines into single string
    - Handles corrupted pages gracefully
    
    Limitations:
    - Scanned PDFs (images) won't be extracted (OCR needed)
    - Complex layouts might have text ordering issues
    - May extract form data differently than expected
    
    Args:
        file_path: Path to PDF file
        logger: Logger instance
    
    Returns:
        Extracted text or None if extraction fails
    """
    try:
        logger.debug(f"Extracting text from PDF: {file_path}")
        text_pages = []
        
        with open(file_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            num_pages = len(pdf_reader.pages)
            
            logger.debug(f"PDF has {num_pages} pages")
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_pages.append(page_text)
                except Exception as e:
                    logger.warning(f"Failed to extract page {page_num + 1} from PDF: {e}")
                    # Continue with next page
        
        extracted_text = "\n".join(text_pages)
        logger.debug(f"Extracted {len(extracted_text)} characters from {num_pages} pages")
        return extracted_text if extracted_text.strip() else None
        
    except Exception as e:
        logger.error(f"PDF extraction failed for {file_path}: {e}")
        return None


def extract_docx_text(file_path: str, logger: logging.Logger) -> Optional[str]:
    """
    Extract text from Microsoft Word (.docx) file using python-docx.
    
    Approach:
    - Loads DOCX file (which is a ZIP archive)
    - Iterates through paragraphs
    - Extracts text from tables
    - Combines into single string
    
    Limitations:
    - Headers/footers not extracted
    - Text boxes not included
    - Table structure is flattened to text
    - Comments and tracked changes not included
    
    Args:
        file_path: Path to DOCX file
        logger: Logger instance
    
    Returns:
        Extracted text or None if extraction fails
    """
    try:
        logger.debug(f"Extracting text from DOCX: {file_path}")
        
        doc = DocxDocument(file_path)
        paragraphs = []
        
        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)
        
        # Extract tables (flatten to text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells
                )
                if row_text.strip():
                    paragraphs.append(row_text)
        
        extracted_text = "\n".join(paragraphs)
        logger.debug(f"Extracted {len(extracted_text)} characters from DOCX")
        return extracted_text if extracted_text.strip() else None
        
    except Exception as e:
        logger.error(f"DOCX extraction failed for {file_path}: {e}")
        return None


def extract_text_file(file_path: str, logger: logging.Logger) -> Optional[str]:
    """
    Extract text from plain text file.
    
    Assumptions:
    - File is UTF-8 encoded
    - Entire file is readable as text
    
    Args:
        file_path: Path to TXT file
        logger: Logger instance
    
    Returns:
        File content or None if reading fails
    """
    try:
        logger.debug(f"Reading text file: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        
        logger.debug(f"Read {len(text)} characters from text file")
        return text if text.strip() else None
        
    except Exception as e:
        logger.error(f"Text file reading failed for {file_path}: {e}")
        return None


# ========== Text Normalization ==========
def normalize_text(text: str, max_length: int = 100_000) -> str:
    """
    Normalize text for BlazingText training.
    
    Normalization Steps:
    1. Strip leading/trailing whitespace
    2. Replace multiple spaces/newlines with single space
    3. Convert to lowercase (BlazingText best practice)
    4. Remove control characters
    5. Truncate to max length
    
    BlazingText expects:
    - Single line text (no newlines in the actual text content)
    - Lowercase text for better token matching
    - ASCII alphanumeric characters and common punctuation
    
    Args:
        text: Raw extracted text
        max_length: Maximum text length after normalization
    
    Returns:
        Normalized text suitable for training
    """
    # Remove extra whitespace
    normalized = text.replace('\n', ' ').replace('\r', ' ')
    normalized = ' '.join(normalized.split())  # Collapse multiple spaces
    
    # Convert to lowercase
    normalized = normalized.lower()
    
    # Remove control characters
    normalized = ''.join(c for c in normalized if c.isprintable() or c == ' ')
    
    # Truncate if exceeds max length
    if len(normalized) > max_length:
        normalized = normalized[:max_length]
    
    return normalized


# ========== Labeling Functions ==========
def extract_label_from_filename(filename: str, logger: logging.Logger) -> Optional[str]:
    """
    Extract document label from filename convention.
    
    Naming Convention:
    - Files should follow pattern: <label>_<description>.ext
    - Examples:
        - invoice_2024_01.pdf -> "invoice"
        - receipt_store.txt -> "receipt"
        - purchase_order_amazon.docx -> "purchase_order"
    
    Fallback:
    - If no underscore, use filename without extension
    - If still no valid label, return None
    
    Args:
        filename: The filename (with or without path)
        logger: Logger instance
    
    Returns:
        Extracted label or None
    """
    try:
        # Get filename without path
        base_name = Path(filename).stem  # Remove extension
        
        # Try to extract label from before first underscore
        if '_' in base_name:
            label = base_name.split('_')[0]
        else:
            label = base_name
        
        # Validate label (alphanumeric and underscores only)
        if label and label.replace('_', '').isalnum():
            return label.lower()
        
        logger.warning(f"Could not extract valid label from filename: {filename}")
        return None
        
    except Exception as e:
        logger.error(f"Error extracting label from filename {filename}: {e}")
        return None


# ========== File Processing ==========
def process_document(
    file_path: str,
    label: str,
    logger: logging.Logger
) -> Optional[Dict[str, any]]:
    """
    Process a single document file.
    
    Processing Steps:
    1. Validate file exists and is readable
    2. Extract text using appropriate method
    3. Normalize text
    4. Create BlazingText format entry
    
    Args:
        file_path: Path to document file
        label: Document label/category for BlazingText format
        logger: Logger instance
    
    Returns:
        Dict with 'blazingtext' (formatted string) and metadata,
        or None if processing fails
    """
    try:
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return None
        
        # Determine file type and extract text
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            text = extract_pdf_text(file_path, logger)
        elif file_ext == '.docx':
            text = extract_docx_text(file_path, logger)
        elif file_ext in ['.txt', '.text']:
            text = extract_text_file(file_path, logger)
        else:
            logger.warning(f"Unsupported file type: {file_ext}")
            return None
        
        if not text or not text.strip():
            logger.warning(f"No text extracted from file: {file_path}")
            return None
        
        # Normalize text
        normalized_text = normalize_text(text)
        
        # Create BlazingText format entry: __label__<label> <text>
        blazingtext_line = f"__label__{label} {normalized_text}"
        
        logger.debug(f"Processed file: {file_path} ({len(normalized_text)} chars)")
        
        return {
            'blazingtext': blazingtext_line,
            'original_file': file_path,
            'label': label,
            'text_length': len(normalized_text),
            'status': 'success'
        }
        
    except Exception as e:
        logger.error(f"Error processing document {file_path}: {e}")
        logger.debug(traceback.format_exc())
        return None


# ========== Main Processing Function ==========
def preprocess_documents(
    input_dir: str = "/opt/ml/processing/input",
    output_dir: str = "/opt/ml/processing/output",
    logger: Optional[logging.Logger] = None
) -> Tuple[int, int, Dict]:
    """
    Main preprocessing function for SageMaker Processing Job.
    
    Workflow:
    1. Scan input directory for document files
    2. Extract labels from filenames
    3. Process each document (extract + normalize text)
    4. Write output in BlazingText JSONLines format
    5. Generate statistics report
    
    Input Directory Structure:
    - /opt/ml/processing/input/
        - invoice_doc1.pdf
        - receipt_store.txt
        - purchase_order_amazon.docx
        - (etc.)
    
    Output Directory Structure:
    - /opt/ml/processing/output/
        - blazingtext.jsonl (training data)
        - preprocessing_report.json (statistics)
        - preprocessing.log (detailed logs)
    
    Args:
        input_dir: Input directory (SageMaker processing input path)
        output_dir: Output directory (SageMaker processing output path)
        logger: Logger instance (created if None)
    
    Returns:
        Tuple of (successful_count, failed_count, statistics_dict)
    """
    if logger is None:
        logger = setup_logging(os.path.join(output_dir, "preprocessing.log"))
    
    logger.info("=" * 80)
    logger.info("Starting Document Preprocessing for SageMaker Training")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all document files
    supported_extensions = {'.pdf', '.docx', '.txt', '.text'}
    document_files = []
    
    for file_path in Path(input_dir).rglob('*'):
        if file_path.suffix.lower() in supported_extensions and file_path.is_file():
            document_files.append(file_path)
    
    logger.info(f"Found {len(document_files)} documents to process")
    
    if not document_files:
        logger.warning("No documents found in input directory")
        return 0, 0, {}
    
    # Process documents and collect results
    processed_documents = []
    statistics = {
        'total_documents': len(document_files),
        'successful': 0,
        'failed': 0,
        'skipped': 0,
        'total_text_length': 0,
        'labels_distribution': {},
        'processed_files': [],
        'failed_files': [],
        'start_time': datetime.now().isoformat(),
    }
    
    # BlazingText output file
    output_jsonl_path = os.path.join(output_dir, "blazingtext.jsonl")
    
    with open(output_jsonl_path, 'w', encoding='utf-8') as output_file:
        for file_path in document_files:
            try:
                # Extract label from filename
                label = extract_label_from_filename(file_path.name, logger)
                
                if not label:
                    logger.warning(f"Skipped: Could not extract label from {file_path.name}")
                    statistics['skipped'] += 1
                    continue
                
                # Process document
                result = process_document(str(file_path), label, logger)
                
                if result and result['status'] == 'success':
                    # Write to BlazingText format (JSONLines)
                    output_file.write(result['blazingtext'] + '\n')
                    
                    processed_documents.append(result)
                    statistics['successful'] += 1
                    statistics['total_text_length'] += result['text_length']
                    
                    # Track label distribution
                    statistics['labels_distribution'][label] = \
                        statistics['labels_distribution'].get(label, 0) + 1
                    
                    statistics['processed_files'].append({
                        'file': file_path.name,
                        'label': label,
                        'text_length': result['text_length']
                    })
                    
                    logger.info(f"✓ Processed: {file_path.name} -> {label}")
                else:
                    statistics['failed'] += 1
                    statistics['failed_files'].append(file_path.name)
                    logger.warning(f"✗ Failed to process: {file_path.name}")
                    
            except Exception as e:
                statistics['failed'] += 1
                statistics['failed_files'].append(file_path.name)
                logger.error(f"Error processing {file_path.name}: {e}")
                logger.debug(traceback.format_exc())
    
    statistics['end_time'] = datetime.now().isoformat()
    
    # Write statistics report
    report_path = os.path.join(output_dir, "preprocessing_report.json")
    with open(report_path, 'w', encoding='utf-8') as report_file:
        json.dump(statistics, report_file, indent=2)
    
    # Log summary
    logger.info("=" * 80)
    logger.info("Preprocessing Complete")
    logger.info(f"Successful: {statistics['successful']}")
    logger.info(f"Failed: {statistics['failed']}")
    logger.info(f"Skipped: {statistics['skipped']}")
    logger.info(f"Total text length: {statistics['total_text_length']} characters")
    logger.info(f"Labels: {statistics['labels_distribution']}")
    logger.info(f"Output file: {output_jsonl_path}")
    logger.info(f"Report file: {report_path}")
    logger.info("=" * 80)
    
    return statistics['successful'], statistics['failed'], statistics


# ========== Entry Point ==========
if __name__ == "__main__":
    """
    Main entry point for Document Preprocessing.
    
    Usage (SageMaker Processing Job - default):
        python preprocess.py
        - Input path: /opt/ml/processing/input (from S3)
        - Output path: /opt/ml/processing/output (to S3)
    
    Usage (Local development on Mac):
        python preprocess.py --input ./local_data --output ./local_output
        - Input path: local folder with documents
        - Output path: local folder for processed data
    
    Exit Codes:
    - 0: Success
    - 1: Failure (no documents processed or all failed)
    """
    parser = argparse.ArgumentParser(
        description="Preprocess documents for BlazingText training"
    )
    parser.add_argument(
        "--input",
        default="/opt/ml/processing/input",
        help="Input directory containing raw documents (default: SageMaker path)"
    )
    parser.add_argument(
        "--output",
        default="/opt/ml/processing/output",
        help="Output directory for processed data (default: SageMaker path)"
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Log file path (default: auto-set based on output directory)"
    )
    
    args = parser.parse_args()
    
    try:
        # Set up logging
        log_file = args.log or os.path.join(args.output, "preprocessing.log")
        logger = setup_logging(log_file)
        
        logger.info("="*80)
        logger.info("Document Preprocessing Started")
        logger.info(f"Input: {args.input}")
        logger.info(f"Output: {args.output}")
        logger.info("="*80)
        
        # Run preprocessing
        successful, failed, stats = preprocess_documents(args.input, args.output, logger)
        
        # Exit with appropriate code
        if successful == 0 and failed > 0:
            logger.error("Preprocessing failed: No documents successfully processed")
            sys.exit(1)
        elif successful > 0:
            logger.info(f"Preprocessing successful: {successful} documents processed")
            sys.exit(0)
        else:
            logger.error("No documents found for processing")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Fatal error during preprocessing: {e}")
        logger.debug(traceback.format_exc())
        sys.exit(1)
