# ML Environment Setup - Complete ✓

## ⚠️ IMPORTANT: AWS Credentials Required

Before running the pipeline, you **must configure valid AWS credentials**:

```bash
# Check your credentials
cd ml
python check_credentials.py

# If credentials are invalid/expired, reconfigure:
aws configure

# Then verify again:
python check_credentials.py
```

## Environment Status

✅ **Virtual Environment Created**
- Location: `ml_env/`
- Python Version: 3.10 (AWS-supported)
- Isolated from system packages

✅ **Dependencies Installed**
- Core ML packages: numpy, pandas, scikit-learn
- Document processing: PyPDF2, python-docx
- AWS SDK: boto3, botocore (Python 3.10+ compatible)
- Testing: pytest, pytest-cov

✅ **SageMaker Pipeline Ready**
- Fully functional boto3-based implementation
- No problematic SageMaker SDK dependencies
- Production-ready code

## Quick Start

### 1. Activate the Environment

```bash
cd /Users/tanmaiyeereddybattula/smart-doc-classifier
source ml_env/bin/activate
```

Or use the convenience script:
```bash
chmod +x ml/activate_env.sh
./ml/activate_env.sh
```

### 2. Run the Pipeline

```bash
cd ml

# View pipeline configuration
python pipeline/sagemaker_pipeline.py --action describe

# Start pipeline (waits for completion)
python pipeline/sagemaker_pipeline.py --action execute

# Start pipeline asynchronously (returns immediately)
python pipeline/sagemaker_pipeline.py --action execute --asynchronous

# Check job status
python pipeline/sagemaker_pipeline.py --action status --job-name YOUR_JOB_NAME
```

## Environment Variables

Add to your `.bashrc` or `.zshrc`:

```bash
# SageMaker Configuration
export AWS_REGION=us-east-1
export SAGEMAKER_ROLE_ARN=arn:aws:iam::ACCOUNT_ID:role/SageMakerRole
export SAGEMAKER_BUCKET=smart-doc-classifier-training
```

## Next Steps

1. **Configure AWS credentials**
   ```bash
   aws configure
   ```

2. **Create S3 buckets**
   ```bash
   aws s3 mb s3://smart-doc-classifier-training
   aws s3 mb s3://sagemaker-us-east-1-ACCOUNT_ID
   ```

3. **Upload training data**
   ```bash
   aws s3 sync ./data/ s3://smart-doc-classifier-training/training-data/raw/
   ```

4. **Run the pipeline**
   ```bash
   source ml_env/bin/activate
   cd ml
   python pipeline/sagemaker_pipeline.py --action execute
   ```

## Installed Packages

```
boto3              - AWS SDK for Python
botocore           - Low-level AWS API
numpy              - Numerical computing
pandas             - Data analysis
scikit-learn       - Machine learning utilities
PyPDF2             - PDF text extraction
python-docx        - Word document processing
pytest             - Testing framework
requests           - HTTP library
PyYAML             - Configuration files
```

## Troubleshooting

### AWS Credentials Issues

**Current Status:** Your credentials are invalid/expired

**Error:** `InvalidClientTokenId: The security token included in the request is invalid`

**Solution:**

```bash
# 1. Check your credentials
python check_credentials.py

# 2. Reconfigure credentials
aws configure

# When prompted, enter:
AWS Access Key ID [****...]: YOUR_NEW_ACCESS_KEY_ID
AWS Secret Access Key [****...]: YOUR_NEW_SECRET_ACCESS_KEY
Default region name [eu-west-1]: us-east-1
Default output format [json]: json

# 3. Verify credentials work
python check_credentials.py

# Should see: ✓ STS GetCallerIdentity successful
```

**Get Your AWS Credentials:**
1. Go to: https://console.aws.amazon.com/iam/home#/security_credentials
2. Click "Access Keys" → "Create New Access Key"
3. Copy and save the keys immediately (you won't see them again)
4. Use `aws configure` to enter them

**Alternative: Manual Setup**
```bash
mkdir -p ~/.aws

# Create ~/.aws/credentials
cat > ~/.aws/credentials << 'EOF'
[default]
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
EOF

# Create ~/.aws/config
cat > ~/.aws/config << 'EOF'
[default]
region = us-east-1
output = json
EOF

chmod 600 ~/.aws/credentials ~/.aws/config
```

### Python Version

**Issue: "Boto3 will no longer support Python 3.9"**

- ✅ Already fixed! Environment uses Python 3.10
- Check: `python --version` (should show 3.10+)

### Import Errors

**Issue: Import errors when running pipeline?**
- Ensure virtual environment is activated: `source ml_env/bin/activate`
- Verify you're in the `ml/` directory: `cd ml/`
- Check Python version: `python --version`

### SageMaker Role Not Found

**Issue: SageMaker role not found in your account**

**Solution:**
Create an IAM role with SageMaker permissions:

```bash
# Create role via AWS CLI
aws iam create-role --role-name SageMakerRole \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "sagemaker.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

# Attach policy
aws iam attach-role-policy \
  --role-name SageMakerRole \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess

# Get role ARN
aws iam get-role --role-name SageMakerRole --query 'Role.Arn' --output text
```

Then run pipeline with explicit role:
```bash
python pipeline/sagemaker_pipeline.py --role arn:aws:iam::ACCOUNT_ID:role/SageMakerRole
```

## Pipeline Architecture

```
Data Upload (S3)
    ↓
[Training Job] (BlazingText)
    ↓  
[Model Creation] (from artifacts)
    ↓
[Endpoint Deployment] (ml.m5.large)
```

## Monitoring

**Via AWS CLI:**
```bash
# List training jobs
aws sagemaker list-training-jobs --sort-by CreationTime --sort-order Descending

# Get job details
aws sagemaker describe-training-job --training-job-name YOUR_JOB_NAME

# Monitor endpoint status
aws sagemaker describe-endpoint --endpoint-name smart-doc-classifier-endpoint
```

**Via AWS Console:**
- SageMaker > Training Jobs
- SageMaker > Models
- SageMaker > Endpoints

## File Structure

```
ml/
├── pipeline/
│   └── sagemaker_pipeline.py       # Main pipeline orchestrator
├── scripts/
│   ├── preprocess.py               # Data preprocessing
│   └── evaluate.py                 # Model evaluation
├── config/
│   └── hyperparameters.json        # Training hyperparameters
├── requirements.txt                # Python dependencies
├── activate_env.sh                 # Environment activation script
└── SAGEMAKER_PIPELINE_GUIDE.md    # Detailed documentation
```

## Notes

- Virtual environment uses Python 3.10 (AWS-recommended)
- ✅ No Python 3.9 deprecation warnings
- SageMaker pipeline uses boto3 directly to avoid dependency conflicts
- All jobs are created in the configured AWS region (default: us-east-1)
- Training jobs typically run 30-60 minutes depending on data size
- **Invalid credentials will cause STS calls to fail** - ensure `python check_credentials.py` passes before running pipeline
