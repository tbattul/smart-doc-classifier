# SageMaker Pipeline Guide

## Overview

The SageMaker pipeline (`ml/pipeline/sagemaker_pipeline.py`) orchestrates a complete ML workflow for document classification:

```
Raw Documents → Preprocessing → Training (BlazingText) → Evaluation → Model → Endpoint
```

## Components

### 1. **Pipeline Steps**

- **PreprocessTrainingData**: Converts raw documents (PDF, DOCX, TXT) to BlazingText format
  - Input: `s3://{bucket}/training-data/raw/`
  - Output: `s3://{bucket}/training-data/processed/`
  - Instance: `ml.m5.xlarge`

- **TrainDocumentClassifier**: Trains a BlazingText model for supervised classification
  - Algorithm: AWS BlazingText (fast text classification)
  - Instance: `ml.p3.2xlarge` (GPU)
  - Hyperparameters: Configured in `config/hyperparameters.json`

- **EvaluateModel**: Computes precision, recall, F1-score, and confusion matrix
  - Output: `evaluation_report.json`, `evaluation_summary.txt`

- **CreateDocumentClassifierModel**: Prepares model artifacts for inference
  - Output: Model suitable for endpoint deployment

### 2. **Configuration Files**

#### `config/hyperparameters.json`
```json
{
  "mode": "supervised",
  "epochs": 15,
  "learning_rate": 0.05,
  "batch_size": 32,
  "vector_dim": 150,
  "word_ngrams": 2,
  "early_stopping": 5
}
```

**Key Parameters:**
- `mode`: "supervised" for classification
- `epochs`: Training iterations
- `learning_rate`: Controls optimization step size
- `vector_dim`: Dimension of word embeddings (150D works well for document classification)
- `word_ngrams`: Use unigrams + bigrams for better context

## Setup Steps

### 1. **Prepare AWS Resources**

```bash
# Create S3 buckets for training data
aws s3 mb s3://smart-doc-classifier-training --region us-east-1
aws s3 mb s3://smart-doc-classifier-models --region us-east-1

# Ensure your IAM role has permissions:
# - S3 read/write access
# - SageMaker full access
# - ECR read access (for algorithm images)
# - CloudWatch Logs write access
```

### 2. **Prepare Training Data**

```bash
# Place raw documents in S3:
# Documents should be in: s3://smart-doc-classifier-training/training-data/raw/
# - .pdf files
# - .docx files
# - .txt files

# The preprocessing step will:
# 1. Extract text from each document
# 2. Label with document type/category
# 3. Convert to BlazingText format: __label__<category> <text>
# 4. Save to: s3://smart-doc-classifier-training/training-data/processed/
```

### 3. **Install Dependencies**

```bash
cd ml
pip install -r requirements.txt
```

## Running the Pipeline

### Option A: From Command Line

```bash
cd ml

# Execute the pipeline
python pipeline/sagemaker_pipeline.py
```

This will:
1. Create the pipeline in SageMaker
2. Start execution
3. Print the execution ARN
4. Return immediately (pipeline runs asynchronously)

### Option B: From Backend Application

The Java backend can trigger pipeline execution via AWS SDK:

```java
// In SageMakerService.java
public void triggerTrainingPipeline() {
    SageMaker client = SageMaker.builder()
        .credentialsProvider(DefaultCredentialsProvider.create())
        .region(Region.US_EAST_1)
        .build();
    
    StartPipelineExecutionResponse response = client.startPipelineExecution(
        r -> r.pipelineName("smart-doc-classifier-pipeline")
    );
    
    System.out.println("Pipeline execution started: " + response.pipelineExecutionArn());
}
```

## Monitoring Pipeline Execution

### Via AWS Console
1. Go to **SageMaker > Pipelines > smart-doc-classifier-pipeline**
2. View execution history and step details
3. Check CloudWatch Logs for detailed output

### Via AWS CLI

```bash
# List all executions
aws sagemaker list-pipeline-executions \
  --pipeline-name smart-doc-classifier-pipeline

# Describe a specific execution
aws sagemaker describe-pipeline-execution \
  --pipeline-execution-arn arn:aws:sagemaker:us-east-1:ACCOUNT_ID:pipeline/...

# Get step execution details
aws sagemaker describe-pipeline-execution \
  --pipeline-execution-arn arn:aws:sagemaker:us-east-1:ACCOUNT_ID:pipeline/...
```

### Via Python

```python
from sagemaker import Session
from sagemaker.workflow.pipeline import PipelineExecution

session = Session()

# Get execution details
execution = PipelineExecution(
    arn="arn:aws:sagemaker:us-east-1:ACCOUNT_ID:pipeline/...",
    sagemaker_session=session
)

status = execution.describe()
print(f"Status: {status['PipelineExecutionStatus']}")
print(f"Started: {status['CreationTime']}")
```

## Pipeline Outputs

### Training Outputs
- **Model Artifacts**: `s3://{bucket}/models/output/model.tar.gz`
- **Training Logs**: CloudWatch Logs group `/aws/sagemaker/TrainingJobs`

### Evaluation Outputs
- **Report**: `s3://{bucket}/models/evaluation/evaluation_report.json`
- **Summary**: `s3://{bucket}/models/evaluation/evaluation_summary.txt`

### Evaluation Report Format
```json
{
  "accuracy": 0.92,
  "macro_f1": 0.88,
  "per_label_metrics": {
    "invoice": {
      "precision": 0.95,
      "recall": 0.92,
      "f1_score": 0.93,
      "support": 150
    },
    "receipt": {
      "precision": 0.88,
      "recall": 0.85,
      "f1_score": 0.86,
      "support": 120
    }
  },
  "confusion_matrix": { ... }
}
```

## Deploying the Model

After successful pipeline execution, deploy the model to an endpoint:

```bash
# Create endpoint configuration
aws sagemaker create-endpoint-config \
  --endpoint-config-name smart-doc-classifier-endpoint-config \
  --production-variants VariantName=Primary,ModelName=smart-doc-classifier-model,InitialInstanceCount=1,InstanceType=ml.m5.large

# Create endpoint
aws sagemaker create-endpoint \
  --endpoint-name smart-doc-classifier-endpoint \
  --endpoint-config-name smart-doc-classifier-endpoint-config
```

Or use the deployment step in the pipeline (currently manual).

## Using the Endpoint

### From Backend (Java)

```java
SageMaker client = SageMaker.builder()
    .credentialsProvider(DefaultCredentialsProvider.create())
    .build();

InvokeEndpointResponse response = client.invokeEndpoint(
    r -> r
        .endpointName("smart-doc-classifier-endpoint")
        .contentType("application/json")
        .body(SdkBytes.fromString(documentText))
);

String prediction = response.body().asUtf8String();
```

### From Python

```python
import boto3
import json

client = boto3.client('sagemaker-runtime', region_name='us-east-1')

response = client.invoke_endpoint(
    EndpointName='smart-doc-classifier-endpoint',
    ContentType='application/json',
    Body=json.dumps({'instances': ["Document text here..."]})
)

result = json.loads(response['Body'].read())
print(result)
```

## Cost Optimization

1. **Use Spot Instances** for training (70% cheaper)
   - Modify `instance_type` to `ml.p3.2xlarge` with Spot

2. **Auto-scaling for Endpoints**
   ```bash
   aws application-autoscaling register-scalable-target \
     --service-namespace sagemaker \
     --resource-id endpoint/smart-doc-classifier-endpoint/variant/Primary \
     --scalable-dimension sagemaker:variant:DesiredInstanceCount \
     --min-capacity 1 --max-capacity 4
   ```

3. **Stop Unused Endpoints**
   ```bash
   aws sagemaker delete-endpoint \
     --endpoint-name smart-doc-classifier-endpoint
   ```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Pipeline fails at preprocessing | Check S3 bucket permissions and document format |
| Training fails | Verify hyperparameters in `config/hyperparameters.json` |
| Low accuracy | Increase `epochs`, adjust `learning_rate`, add more training data |
| Endpoint creation fails | Ensure model artifacts exist in S3 |
| High costs | Use Spot instances, reduce `instance_type`, delete unused endpoints |

## Example: Complete Workflow

```bash
# 1. Upload documents to S3
aws s3 sync ./documents/ s3://smart-doc-classifier-training/training-data/raw/

# 2. Run pipeline
python ml/pipeline/sagemaker_pipeline.py

# 3. Monitor execution (takes ~30-45 minutes)
aws sagemaker list-pipeline-executions \
  --pipeline-name smart-doc-classifier-pipeline

# 4. Check evaluation metrics
aws s3 cp \
  s3://smart-doc-classifier-training/models/evaluation/evaluation_report.json \
  ./evaluation_report.json

# 5. Deploy endpoint
python ml/deploy_endpoint.py

# 6. Test predictions
curl -X POST http://localhost:8080/api/classify \
  -H "Content-Type: application/json" \
  -d '{"document": "This is an invoice..."}'
```

## References

- [AWS SageMaker Pipelines Documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines.html)
- [BlazingText Algorithm](https://docs.aws.amazon.com/sagemaker/latest/dg/blazingtext.html)
- [SageMaker Python SDK](https://sagemaker.readthedocs.io/)
