#!/usr/bin/env python3
"""
AWS Credentials Checker - Diagnoses credential configuration issues.

Usage:
    python check_credentials.py
"""

import os
import sys
import logging
import boto3
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def check_aws_credentials():
    """Check AWS credentials configuration."""
    logger.info("\n" + "="*70)
    logger.info("AWS CREDENTIALS CHECKER")
    logger.info("="*70 + "\n")

    # Check 1: Environment variables
    logger.info("1. Environment Variables:")
    env_vars = {
        "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
        "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
        "AWS_SESSION_TOKEN": os.getenv("AWS_SESSION_TOKEN"),
        "AWS_PROFILE": os.getenv("AWS_PROFILE"),
        "AWS_REGION": os.getenv("AWS_REGION", "us-east-1"),
    }

    for key, value in env_vars.items():
        if value:
            display = "*" * (len(value) - 4) + value[-4:] if len(value) > 4 else "***"
            logger.info(f"   ✓ {key}: {display}")
        else:
            logger.info(f"   ✗ {key}: not set")

    # Check 2: Credentials file
    logger.info("\n2. Credentials File:")
    creds_file = Path.home() / ".aws" / "credentials"
    if creds_file.exists():
        logger.info(f"   ✓ Found: {creds_file}")
        with open(creds_file) as f:
            content = f.read()
            profiles = [line[1:-1] for line in content.split('\n') if line.startswith('[')]
            for profile in profiles:
                logger.info(f"      - Profile: [{profile}]")
    else:
        logger.info(f"   ✗ Not found: {creds_file}")

    # Check 3: Config file
    logger.info("\n3. Config File:")
    config_file = Path.home() / ".aws" / "config"
    if config_file.exists():
        logger.info(f"   ✓ Found: {config_file}")
    else:
        logger.info(f"   ✗ Not found: {config_file}")

    # Check 4: Boto3 credentials
    logger.info("\n4. Boto3 Session:")
    try:
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials:
            logger.info(f"   ✓ Credentials loaded")
            logger.info(f"      - Access Key: {credentials.access_key[:-4] if credentials.access_key else 'None'}...")
            logger.info(f"      - Region: {session.region_name or 'default'}")
        else:
            logger.info(f"   ✗ No credentials found in session")
    except Exception as e:
        logger.error(f"   ✗ Error: {e}")

    # Check 5: Test STS call
    logger.info("\n5. AWS STS Test:")
    try:
        sts = boto3.client("sts")
        identity = sts.get_caller_identity()
        logger.info(f"   ✓ STS GetCallerIdentity successful")
        logger.info(f"      - Account: {identity['Account']}")
        logger.info(f"      - User ARN: {identity['Arn']}")
    except Exception as e:
        logger.error(f"   ✗ STS call failed: {e}")
        logger.error(f"\n   SOLUTION:")
        logger.error(f"   - Credentials may be invalid or expired")
        logger.error(f"   - Run: aws configure")
        logger.error(f"   - Enter valid AWS Access Key ID and Secret Access Key")

    # Check 6: SageMaker permissions
    logger.info("\n6. SageMaker Permissions:")
    try:
        sm = boto3.client("sagemaker")
        sm.list_training_jobs(MaxResults=1)
        logger.info(f"   ✓ SageMaker ListTrainingJobs permission OK")
    except Exception as e:
        logger.warning(f"   ⚠ SageMaker access may be limited: {e}")

    logger.info("\n" + "="*70 + "\n")


def setup_credentials():
    """Interactive credentials setup."""
    logger.info("\n" + "="*70)
    logger.info("AWS CREDENTIALS SETUP")
    logger.info("="*70 + "\n")

    logger.info("To set up AWS credentials:\n")
    logger.info("Option 1: Using AWS CLI (Recommended)")
    logger.info("  1. Run: aws configure")
    logger.info("  2. Enter your Access Key ID")
    logger.info("  3. Enter your Secret Access Key")
    logger.info("  4. Enter default region (us-east-1)")
    logger.info("  5. Enter default output format (json)\n")

    logger.info("Option 2: Manual Setup")
    logger.info("  1. Create directory: mkdir -p ~/.aws")
    logger.info("  2. Create file: ~/.aws/credentials")
    logger.info("  3. Add content:")
    logger.info("     [default]")
    logger.info("     aws_access_key_id = YOUR_ACCESS_KEY")
    logger.info("     aws_secret_access_key = YOUR_SECRET_KEY\n")

    logger.info("Option 3: Environment Variables")
    logger.info("  export AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY")
    logger.info("  export AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY")
    logger.info("  export AWS_REGION=us-east-1\n")

    logger.info("Get your credentials from:")
    logger.info("  https://console.aws.amazon.com/iam/home#/security_credentials\n")
    logger.info("="*70 + "\n")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Check AWS credentials")
    parser.add_argument("--setup", action="store_true", help="Show setup instructions")
    args = parser.parse_args()

    if args.setup:
        setup_credentials()
    else:
        check_aws_credentials()


if __name__ == "__main__":
    main()
