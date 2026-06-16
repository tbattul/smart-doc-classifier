package com.docclassify.service;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import software.amazon.awssdk.core.sync.RequestBody;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.model.GetObjectRequest;
import software.amazon.awssdk.services.s3.model.GetObjectResponse;
import software.amazon.awssdk.services.s3.model.PutObjectRequest;
import software.amazon.awssdk.services.s3.model.PutObjectResponse;
import software.amazon.awssdk.services.s3.model.NoSuchKeyException;
import software.amazon.awssdk.services.s3.model.NoSuchBucketException;
import software.amazon.awssdk.services.s3.model.S3Exception;

import java.io.IOException;
import java.nio.charset.StandardCharsets;

/**
 * Service for AWS S3 operations.
 * 
 * This service handles:
 * 1. Retrieving documents from S3 for classification
 * 2. Storing classification results for audit trail
 * 3. Error handling for S3 operations (bucket/key not found, permissions, etc.)
 * 
 * AWS S3 Architecture:
 * - Bucket structure: documents/ for input, results/ for output, training-data/ for ML
 * - Naming convention: documents/{documentId}, results/{documentId}-{timestamp}.json
 * - Server-side encryption: Recommended for production (SSE-S3 or KMS)
 * - Lifecycle policies: Auto-archive or delete old results
 * 
 * Configuration (from application.properties or environment):
 * - s3.bucket.documents: Bucket for input documents
 * - s3.bucket.results: Bucket for classification results
 * - s3.region: AWS region (auto-detected if not specified)
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class S3Service {
    
    private final S3Client s3Client;
    
    @Value("${s3.bucket.documents:smart-doc-classifier-documents}")
    private String documentsBucket;
    
    @Value("${s3.bucket.results:smart-doc-classifier-results}")
    private String resultsBucket;
    
    /**
     * Retrieves a document from S3.
     * 
     * Use cases:
     * - Retrieve document by ID for classification
     * - Load test documents for validation
     * - Retrieve raw documents for audit trail
     * 
     * AWS SDK v2 specifics:
     * - GetObjectRequest specifies bucket and key
     * - Response includes object metadata and body stream
     * - Auto-closes response stream (use try-with-resources)
     * 
     * Error Handling:
     * - NoSuchKeyException: Document not found
     * - NoSuchBucketException: Bucket doesn't exist
     * - S3Exception: Other S3 errors (permissions, service issues)
     * 
     * @param s3Key The S3 object key (full path)
     * @return File content as byte array
     * @throws RuntimeException if document retrieval fails
     */
    public byte[] getDocumentFromS3(String s3Key) {
        try {
            log.debug("Retrieving document from S3: s3://{}/{}", documentsBucket, s3Key);
            
            GetObjectRequest request = GetObjectRequest.builder()
                    .bucket(documentsBucket)
                    .key(s3Key)
                    .build();
            
            GetObjectResponse response = s3Client.getObject(request);
            byte[] data = response.readAllBytes();
            
            log.info("Successfully retrieved document from S3: s3://{}/{} ({} bytes)",
                    documentsBucket, s3Key, data.length);
            
            return data;
            
        } catch (NoSuchKeyException e) {
            log.error("Document not found in S3: s3://{}/{}", documentsBucket, s3Key);
            throw new RuntimeException(
                    String.format("Document not found: %s", s3Key), e);
                    
        } catch (NoSuchBucketException e) {
            log.error("Bucket not found: {}", documentsBucket);
            throw new RuntimeException(
                    String.format("S3 bucket does not exist: %s", documentsBucket), e);
                    
        } catch (S3Exception e) {
            log.error("S3 error retrieving document: {} [Error Code: {}]",
                    s3Key, e.awsErrorDetails() != null ? e.awsErrorDetails().errorCode() : "unknown", e);
            throw new RuntimeException(
                    String.format("S3 operation failed: %s", e.getMessage()), e);
                    
        } catch (IOException e) {
            log.error("IO error reading S3 object: {}", s3Key, e);
            throw new RuntimeException(
                    String.format("Failed to read S3 object: %s", e.getMessage()), e);
        }
    }
    
    /**
     * Stores classification result in S3 for audit trail and analytics.
     * 
     * Result storage design:
     * - Format: JSON with timestamp, document ID, classification result, confidence
     * - Path: results/{documentId}/{timestamp}.json
     * - Enables easy analytics and audit trail queries
     * - Can be analyzed with Athena for cost-effective querying
     * 
     * AWS S3 Best Practices:
     * - Use S3 Object Tagging for cost allocation and lifecycle policies
     * - Enable CloudTrail for audit logging
     * - Use S3 Inventory for large-scale analysis
     * - Enable versioning if audit trail requires immutability
     * 
     * @param s3Key The S3 object key for result (typically results/{documentId}-{timestamp}.json)
     * @param resultJson The classification result as JSON string
     * @throws RuntimeException if storage fails
     */
    public void storeClassificationResult(String s3Key, String resultJson) {
        try {
            log.debug("Storing classification result to S3: s3://{}/{}", resultsBucket, s3Key);
            
            byte[] data = resultJson.getBytes(StandardCharsets.UTF_8);
            
            PutObjectRequest request = PutObjectRequest.builder()
                    .bucket(resultsBucket)
                    .key(s3Key)
                    .contentType("application/json")
                    .contentLength((long) data.length)
                    // Optional: Add metadata for tracking
                    .metadata("timestamp", String.valueOf(System.currentTimeMillis()))
                    .build();
            
            PutObjectResponse response = s3Client.putObject(request, RequestBody.fromBytes(data));
            
            log.info("Successfully stored classification result to S3: s3://{}/{} (ETag: {})",
                    resultsBucket, s3Key, response.eTag());
            
        } catch (NoSuchBucketException e) {
            log.error("Results bucket not found: {}", resultsBucket);
            throw new RuntimeException(
                    String.format("S3 results bucket does not exist: %s", resultsBucket), e);
                    
        } catch (S3Exception e) {
            log.error("S3 error storing result: {} [Error Code: {}]",
                    s3Key, e.awsErrorDetails() != null ? e.awsErrorDetails().errorCode() : "unknown", e);
            throw new RuntimeException(
                    String.format("S3 operation failed: %s", e.getMessage()), e);
                    
        } catch (Exception e) {
            log.error("Error storing classification result to S3: {}", s3Key, e);
            throw new RuntimeException(
                    String.format("Failed to store result in S3: %s", e.getMessage()), e);
        }
    }
    
    /**
     * Retrieves the documents bucket name.
     * Useful for logging and debugging.
     * 
     * @return Name of the S3 bucket for documents
     */
    public String getDocumentsBucket() {
        return documentsBucket;
    }
    
    /**
     * Retrieves the results bucket name.
     * Useful for logging and debugging.
     * 
     * @return Name of the S3 bucket for results
     */
    public String getResultsBucket() {
        return resultsBucket;
    }
}
