#!/usr/bin/env python3
"""
Quick Start Guide - Smart Document Classifier ML Pipeline

This guide helps you get started with the SageMaker pipeline.
"""

import subprocess
import sys


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(text)
    print("="*70 + "\n")


def run_cmd(cmd, description):
    """Run a command and report status."""
    print(f"→ {description}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"  ✓ Success")
        return True
    else:
        print(f"  ✗ Failed: {result.stderr.split(chr(10))[0]}")
        return False


def main():
    """Main entry point."""
    print_header("SMART DOCUMENT CLASSIFIER - QUICK START")

    print("STEP 1: Environment Activation")
    print("-" * 70)
    print("Run this command to activate the ML environment:\n")
    print("  cd /Users/tanmaiyeereddybattula/smart-doc-classifier")
    print("  source ml_env/bin/activate\n")

    print("STEP 2: Check AWS Credentials")
    print("-" * 70)
    print("Run this to check your AWS credentials:\n")
    print("  cd ml")
    print("  python check_credentials.py\n")

    print("Expected output:")
    print("  ✓ Credentials loaded")
    print("  ✓ STS GetCallerIdentity successful\n")

    print("If you see ✗ errors:")
    print("  1. Run: aws configure")
    print("  2. Enter your AWS Access Key ID")
    print("  3. Enter your AWS Secret Access Key")
    print("  4. Use region: us-east-1")
    print("  5. Run check_credentials.py again\n")

    print("STEP 3: Prepare Training Data Locally")
    print("-" * 70)
    print("Create sample documents locally first:\n")
    print("  mkdir -p local_data/{invoices,receipts,contracts}")
    print("  echo '__label__invoices Sample invoice text' > local_data/invoices/sample.txt")
    print("  echo '__label__receipts Sample receipt text' > local_data/receipts/sample.txt")
    print("  echo '__label__contracts Sample contract text' > local_data/contracts/sample.txt\n")

    print("Documents should be:")
    print("  - PDF files (.pdf)")
    print("  - Word documents (.docx)")
    print("  - Text files (.txt)")
    print("  - Organized by folder (folder name becomes label)\n")

    print("STEP 4: Preprocess Data Locally (On Mac)")
    print("-" * 70)
    print("Test preprocessing locally before SageMaker:\n")
    print("  mkdir -p local_output")
    print("  python scripts/preprocess.py --input ./local_data --output ./local_output\n")

    print("This will:")
    print("  1. Read documents from local_data/")
    print("  2. Extract and normalize text")
    print("  3. Generate blazingtext.jsonl (BlazingText format)")
    print("  4. Create preprocessing_report.json\n")

    print("Verify output format:")
    print("  cat local_output/blazingtext.jsonl")
    print("  # Should show: __label__<category> <text>\n")

    print("STEP 5: Upload to S3")
    print("-" * 70)
    print("Once preprocessing looks good, upload to S3:\n")
    print("  # Create S3 bucket")
    print("  aws s3 mb s3://smart-doc-classifier-training\n")
    print("  # Upload processed data")
    print("  aws s3 sync local_output/ s3://smart-doc-classifier-training/training-data/processed/\n")

    print("STEP 6: Run the Pipeline (On SageMaker)")
    print("-" * 70)
    print("Start the SageMaker training pipeline:\n")
    print("  cd ml")
    print("  python pipeline/sagemaker_pipeline.py --action execute\n")

    print("Pipeline will:")
    print("  1. Read processed data from S3")
    print("  2. Train BlazingText model on ml.m5.large (cheap CPU) (10-30 minutes)")
    print("  3. Create inference endpoint\n")

    print("Alternative - Run Asynchronously")
    print("  python pipeline/sagemaker_pipeline.py --action execute --asynchronous\n")

    print("STEP 7: Monitor Progress")
    print("-" * 70)
    print("Check pipeline progress:\n")
    print("  # View pipeline config")
    print("  python pipeline/sagemaker_pipeline.py --action describe\n")
    print("  # Check job status")
    print("  python pipeline/sagemaker_pipeline.py --action status --job-name JOB_NAME\n")
    print("Or use AWS Console:")
    print("  https://console.aws.amazon.com/sagemaker/\n")

    print_header("SYSTEM STATUS")
    
    print("Environment Configuration:")
    result = subprocess.run(
        "cd /Users/tanmaiyeereddybattula/smart-doc-classifier && source ml_env/bin/activate && python --version",
        shell=True,
        capture_output=True,
        text=True
    )
    print(f"  Python: {result.stdout.strip()}")
    print(f"  Location: ml_env/")
    print()

    print("Required Packages:")
    packages = ["boto3", "numpy", "pandas", "PyPDF2", "python-docx"]
    result = subprocess.run(
        "cd /Users/tanmaiyeereddybattula/smart-doc-classifier && source ml_env/bin/activate && pip list",
        shell=True,
        capture_output=True,
        text=True
    )
    for pkg in packages:
        if pkg.lower() in result.stdout.lower():
            print(f"  ✓ {pkg}")
        else:
            print(f"  ✗ {pkg}")
    print()

    print_header("TROUBLESHOOTING")

    print("Issue: InvalidClientTokenId (invalid credentials)")
    print("Solution:")
    print("  1. aws configure")
    print("  2. Enter valid AWS Access Key ID and Secret Access Key")
    print("  3. python check_credentials.py")
    print("  4. Verify ✓ STS GetCallerIdentity successful\n")

    print("Issue: Python 3.9 deprecation warning")
    print("✓ Already fixed! Using Python 3.10+\n")

    print("Issue: Module not found errors")
    print("Solution:")
    print("  1. Ensure venv is activated: source ml_env/bin/activate")
    print("  2. Check working directory: cd ml/")
    print("  3. Verify Python: python --version (should show 3.10+)\n")

    print_header("RESOURCES")

    print("Documentation:")
    print("  - SETUP_COMPLETE.md: Environment setup details")
    print("  - SAGEMAKER_PIPELINE_GUIDE.md: Pipeline reference\n")

    print("File Structure:")
    print("  ml/")
    print("  ├── pipeline/sagemaker_pipeline.py     # Main pipeline")
    print("  ├── scripts/preprocess.py              # Data preprocessing")
    print("  ├── scripts/evaluate.py                # Model evaluation")
    print("  ├── check_credentials.py               # Credential checker")
    print("  ├── config/hyperparameters.json        # Training config")
    print("  └── requirements.txt                   # Dependencies\n")

    print_header("NEXT STEPS (LOCAL FIRST)")

    print("1. Activate environment: source ml_env/bin/activate")
    print("2. Create sample data: mkdir -p local_data/{invoices,receipts,contracts}")
    print("3. Add documents to local_data/")
    print("4. Preprocess: python scripts/preprocess.py --input ./local_data --output ./local_output")
    print("5. Verify: cat local_output/blazingtext.jsonl")
    print("6. Check AWS creds: python check_credentials.py")
    print("7. Upload to S3: aws s3 sync local_output/ s3://smart-doc-classifier-training/training-data/processed/")
    print("8. Run pipeline: python pipeline/sagemaker_pipeline.py --action execute\n")


if __name__ == "__main__":
    main()
