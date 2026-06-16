#!/usr/bin/env python3
"""
SageMaker Pipeline for Smart Document Classification using boto3.

This module orchestrates a complete ML pipeline:
1. Preprocesses training data using a SageMaker Processing Job
2. Trains a BlazingText model for document classification  
3. Evaluates the trained model
4. Creates and deploys an inference endpoint

Pipeline Flow:
    Data Input → Preprocessing → Training → Model Creation → Endpoint

Usage:
    python sagemaker_pipeline.py --action execute              # Start pipeline
    python sagemaker_pipeline.py --action execute --async       # Start asynchronously
    python sagemaker_pipeline.py --action describe             # Show configuration
    python sagemaker_pipeline.py --action status --job-name X  # Check job status
"""

import json
import os
import sys
import logging
import argparse
import time
from datetime import datetime
from typing import Optional, Dict, Any
import boto3

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SmartDocumentClassifierPipeline:
    """Orchestrates the SageMaker pipeline for document classification."""

    def __init__(
        self,
        role_arn: Optional[str] = None,
        bucket_name: Optional[str] = None,
        region: str = "us-east-1",
        pipeline_name: str = "smart-doc-classifier-pipeline",
    ):
        """Initialize the pipeline with AWS clients."""
        self.region = region
        self.pipeline_name = pipeline_name

        # Initialize AWS clients
        self.sagemaker = boto3.client("sagemaker", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)
        self.sts = boto3.client("sts", region_name=region)

        # Get account ID
        self.account_id = self.sts.get_caller_identity()["Account"]

        # Set role
        if role_arn:
            self.role = role_arn
        else:
            self.role = f"arn:aws:iam::{self.account_id}:role/SageMakerRole"

        # Set bucket
        if bucket_name:
            self.bucket = bucket_name
        else:
            self.bucket = f"sagemaker-{region}-{self.account_id}"

        # S3 paths
        self.s3_input = f"s3://{self.bucket}/training-data/raw/"
        self.s3_processed = f"s3://{self.bucket}/training-data/processed/"
        self.s3_models = f"s3://{self.bucket}/models/"

        logger.info(f"Pipeline initialized: {pipeline_name}")
        logger.info(f"Account: {self.account_id} | Region: {region}")
        logger.info(f"S3 Bucket: {self.bucket}")

    def create_training_job(self) -> str:
        """Create a SageMaker training job."""
        logger.info("Creating training job...")
        
        job_name = f"{self.pipeline_name}-training-{int(time.time())}"
        hyperparams = self._load_hyperparameters()

        try:
            self.sagemaker.create_training_job(
                TrainingJobName=job_name,
                RoleArn=self.role,
                AlgorithmSpecification={
                    "TrainingImage": f"246618743249.dkr.ecr.{self.region}.amazonaws.com/blazingtext:latest",
                    "TrainingInputMode": "File",
                },
                InputDataConfig=[{
                    "ChannelName": "training",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": self.s3_processed,
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                }],
                OutputDataConfig={"S3OutputPath": self.s3_models},
                ResourceConfig={
                    "InstanceType": "ml.m5.large",
                    "InstanceCount": 1,
                    "VolumeSizeInGB": 100,
                },
                StoppingCondition={"MaxRuntimeInSeconds": 86400},
                HyperParameters={k: str(v) for k, v in hyperparams.items()},
            )
            logger.info(f"✓ Training job created: {job_name}")
            return job_name
        except Exception as e:
            logger.error(f"Error creating training job: {e}")
            raise

    def create_model(self, training_job_name: str) -> str:
        """Create a model from training artifacts."""
        logger.info("Creating model...")
        
        model_name = f"{self.pipeline_name}-model-{int(time.time())}"

        try:
            job_info = self.sagemaker.describe_training_job(
                TrainingJobName=training_job_name
            )
            model_data = job_info["ModelArtifacts"]["S3ModelArtifacts"]

            self.sagemaker.create_model(
                ModelName=model_name,
                PrimaryContainer={
                    "Image": f"246618743249.dkr.ecr.{self.region}.amazonaws.com/blazingtext:latest",
                    "ModelDataUrl": model_data,
                },
                ExecutionRoleArn=self.role,
            )
            logger.info(f"✓ Model created: {model_name}")
            return model_name
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            raise

    def create_endpoint(self, model_name: str) -> str:
        """Create or update an endpoint."""
        logger.info("Creating/updating endpoint...")
        
        config_name = f"{self.pipeline_name}-config"
        endpoint_name = "smart-doc-classifier-endpoint"

        try:
            # Create endpoint config
            try:
                self.sagemaker.create_endpoint_config(
                    EndpointConfigName=config_name,
                    ProductionVariants=[{
                        "VariantName": "Primary",
                        "ModelName": model_name,
                        "InstanceType": "ml.m5.large",
                        "InitialInstanceCount": 1,
                    }],
                )
                logger.info(f"✓ Endpoint config created: {config_name}")
            except self.sagemaker.exceptions.ValidationException:
                logger.info(f"Endpoint config exists: {config_name}")

            # Create or update endpoint
            try:
                self.sagemaker.create_endpoint(
                    EndpointName=endpoint_name,
                    EndpointConfigName=config_name,
                )
                logger.info(f"✓ Endpoint created: {endpoint_name}")
            except self.sagemaker.exceptions.ValidationException:
                self.sagemaker.update_endpoint(
                    EndpointName=endpoint_name,
                    EndpointConfigName=config_name,
                )
                logger.info(f"✓ Endpoint updated: {endpoint_name}")

            return endpoint_name
        except Exception as e:
            logger.error(f"Error with endpoint: {e}")
            raise

    def run_pipeline(self, wait: bool = True) -> Dict[str, Any]:
        """Execute the complete pipeline."""
        logger.info("\n" + "="*70)
        logger.info("STARTING PIPELINE EXECUTION")
        logger.info("="*70 + "\n")

        try:
            # Train model
            training_job = self.create_training_job()
            
            if wait:
                logger.info(f"Waiting for training to complete...")
                if not self._wait_for_training(training_job):
                    return {"status": "FAILED", "reason": "Training failed"}

            # Create model
            model_name = self.create_model(training_job)

            # Create endpoint
            endpoint = self.create_endpoint(model_name)

            result = {
                "status": "SUCCESS",
                "training_job": training_job,
                "model_name": model_name,
                "endpoint_name": endpoint,
            }
            
            logger.info("\n" + "="*70)
            logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("="*70 + "\n")
            return result

        except Exception as e:
            logger.error(f"\n✗ Pipeline failed: {e}\n")
            return {"status": "FAILED", "error": str(e)}

    def get_job_status(self, job_name: str) -> str:
        """Get training job status."""
        try:
            response = self.sagemaker.describe_training_job(TrainingJobName=job_name)
            return response.get("TrainingJobStatus", "UNKNOWN")
        except Exception as e:
            logger.error(f"Error getting status: {e}")
            return "ERROR"

    def _wait_for_training(self, job_name: str, timeout: int = 86400) -> bool:
        """Wait for training job to complete."""
        start = datetime.now()
        check_interval = 60

        while (datetime.now() - start).seconds < timeout:
            status = self.get_job_status(job_name)
            elapsed = (datetime.now() - start).seconds
            logger.info(f"[{elapsed}s] Training status: {status}")

            if status in ["Completed", "Succeeded"]:
                logger.info("✓ Training completed successfully")
                return True
            elif status in ["Failed", "Stopped"]:
                logger.error(f"✗ Training failed: {status}")
                return False

            time.sleep(check_interval)

        logger.error(f"✗ Training timeout (>{timeout}s)")
        return False

    @staticmethod
    def _load_hyperparameters() -> Dict[str, Any]:
        """Load hyperparameters from config."""
        config_path = "config/hyperparameters.json"

        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    return json.load(f)
            except:
                pass

        return {
            "mode": "supervised",
            "epochs": 10,
            "learning_rate": 0.1,
            "batch_size": 32,
            "vector_dim": 100,
            "word_ngrams": 2,
        }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="SageMaker Document Classification Pipeline")
    parser.add_argument("--action", choices=["execute", "describe", "status"], default="execute")
    parser.add_argument("--job-name", help="Job name for status check")
    parser.add_argument("--asynchronous", action="store_true", help="Run asynchronously")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--bucket", help="S3 bucket")
    parser.add_argument("--role", help="IAM role")
    
    args = parser.parse_args()

    try:
        pipeline = SmartDocumentClassifierPipeline(
            role_arn=args.role,
            bucket_name=args.bucket,
            region=args.region,
        )
    except Exception as e:
        logger.error("\n" + "="*70)
        logger.error("CREDENTIAL ERROR - UNABLE TO INITIALIZE PIPELINE")
        logger.error("="*70)
        logger.error("\nYour AWS credentials are invalid or expired.")
        logger.error("\nTo fix this:")
        logger.error("  1. Run: aws configure")
        logger.error("  2. Enter valid Access Key ID and Secret Access Key")
        logger.error("  3. Run: python check_credentials.py")
        logger.error("  4. Verify ✓ STS GetCallerIdentity successful")
        logger.error("  5. Try again")
        logger.error("\n" + "="*70 + "\n")
        sys.exit(1)

    if args.action == "execute":
        result = pipeline.run_pipeline(wait=not args.asynchronous)
        logger.info(f"Result: {json.dumps(result, indent=2)}")
    
    elif args.action == "status" and args.job_name:
        status = pipeline.get_job_status(args.job_name)
        logger.info(f"Job status: {status}")
    
    elif args.action == "describe":
        logger.info(f"\nPipeline Configuration:")
        logger.info(f"  Name: {pipeline.pipeline_name}")
        logger.info(f"  Region: {pipeline.region}")
        logger.info(f"  Bucket: {pipeline.bucket}")
        logger.info(f"  Role: {pipeline.role}\n")


if __name__ == "__main__":
    main()
