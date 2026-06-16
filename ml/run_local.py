#!/usr/bin/env python3
"""
Quick Local Preprocessing Runner

Run preprocessing locally on your Mac before uploading to SageMaker.

Usage:
    python run_local.py                # Uses ./local_data and ./local_output
    python run_local.py --input /path/to/docs --output /path/to/output
"""

import sys
import subprocess
import os
from pathlib import Path


def main():
    """Run local preprocessing."""
    print("\n" + "="*70)
    print("LOCAL DOCUMENT PREPROCESSING")
    print("="*70 + "\n")
    
    # Parse arguments
    input_dir = "./local_data"
    output_dir = "./local_output"
    
    if "--input" in sys.argv:
        idx = sys.argv.index("--input")
        if idx + 1 < len(sys.argv):
            input_dir = sys.argv[idx + 1]
    
    if "--output" in sys.argv:
        idx = sys.argv.index("--output")
        if idx + 1 < len(sys.argv):
            output_dir = sys.argv[idx + 1]
    
    # Create directories if they don't exist
    Path(input_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Input directory:  {os.path.abspath(input_dir)}")
    print(f"Output directory: {os.path.abspath(output_dir)}\n")
    
    # Check if input has any documents
    input_path = Path(input_dir)
    docs = list(input_path.rglob("*.txt")) + \
           list(input_path.rglob("*.pdf")) + \
           list(input_path.rglob("*.docx"))
    
    if not docs:
        print("⚠ No documents found in input directory!")
        print("\nTo add sample documents, run:")
        print(f"  mkdir -p {input_dir}/invoices")
        print(f"  mkdir -p {input_dir}/receipts")
        print(f"  mkdir -p {input_dir}/contracts")
        print(f"  echo 'Sample invoice text' > {input_dir}/invoices/sample.txt")
        print(f"  echo 'Sample receipt text' > {input_dir}/receipts/sample.txt")
        print(f"  echo 'Sample contract text' > {input_dir}/contracts/sample.txt\n")
        return 1
    
    print(f"✓ Found {len(docs)} documents\n")
    
    # Run preprocessing
    print("Running preprocessing...\n")
    cmd = [
        sys.executable,
        "scripts/preprocess.py",
        "--input", input_dir,
        "--output", output_dir
    ]
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode == 0:
        print("\n" + "="*70)
        print("✓ PREPROCESSING COMPLETE")
        print("="*70 + "\n")
        
        # Check output
        output_jsonl = Path(output_dir) / "blazingtext.jsonl"
        if output_jsonl.exists():
            with open(output_jsonl) as f:
                lines = f.readlines()
            print(f"Output file: {output_jsonl}")
            print(f"Records: {len(lines)}")
            print(f"\nFirst record:\n  {lines[0].strip()}\n")
            
            # Show report
            report_file = Path(output_dir) / "preprocessing_report.json"
            if report_file.exists():
                print(f"Report: {report_file}")
                print(f"Full report saved - check {output_dir}/preprocessing_report.json\n")
            
            print("Next steps:")
            print("  1. Review the output above")
            print("  2. Upload to S3:")
            print(f"     aws s3 sync {output_dir}/ s3://smart-doc-classifier-training/training-data/processed/")
            print("  3. Run SageMaker pipeline:")
            print("     python pipeline/sagemaker_pipeline.py --action execute\n")
            return 0
    else:
        print("\n✗ Preprocessing failed!")
        print("Check the logs above for details.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
