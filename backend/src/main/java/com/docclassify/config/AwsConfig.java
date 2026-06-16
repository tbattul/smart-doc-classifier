package com.docclassify.config;

import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.sagemakerruntime.SageMakerRuntimeClient;

/**
 * AWS SDK v2 Configuration.
 * 
 * This configuration class sets up AWS service clients using the AWS SDK v2.
 * AWS SDK v2 key features:
 * - Asynchronous I/O support (though we use sync here for simplicity)
 * - Structured exception hierarchy
 * - Better connection pooling and resource management
 * - Native support for credential chains (IAM roles, environment variables, etc.)
 * 
 * Production Considerations:
 * 1. Clients are thread-safe and should be reused (singleton scope is correct)
 * 2. Credentials are automatically resolved from:
 *    - Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
 *    - System properties
 *    - ~/.aws/credentials
 *    - EC2/ECS metadata service (when running in AWS)
 * 3. Region is resolved from:
 *    - Environment variable (AWS_REGION)
 *    - ~/.aws/config
 *    - System property (aws.region)
 * 
 * For ECS Fargate deployment, ensure:
 * - IAM task role has permissions for SageMaker InvokeEndpoint and S3 operations
 * - AWS_REGION environment variable is set by ECS task definition
 */
@Slf4j
@Configuration
public class AwsConfig {
    
    /**
     * Creates a SageMakerRuntimeClient bean.
     * 
     * This client is specifically for inference-time operations (InvokeEndpoint).
     * It's separate from the general SageMaker client to reduce dependency bloat.
     * 
     * The client uses:
     * - Default credential provider chain (automatic IAM role resolution in ECS/EC2)
     * - Default region provider (AWS_REGION environment variable)
     * - Connection pooling with default settings
     * 
     * Resource Management:
     * - Spring manages lifecycle (client closed on application shutdown)
     * - Client is thread-safe and can be shared across all requests
     * 
     * @return SageMakerRuntimeClient configured for the default AWS region
     */
    @Bean
    public SageMakerRuntimeClient sageMakerRuntimeClient() {
        log.info("Initializing SageMakerRuntimeClient with default credentials and region");
        
        SageMakerRuntimeClient client = SageMakerRuntimeClient.builder()
                // Uses default region provider (environment, config file, or metadata)
                // Uses default credential provider (IAM role, environment, credentials file)
                .build();
        
        // Log endpoint resolver info for debugging (optional)
        log.debug("SageMakerRuntimeClient initialized successfully");
        return client;
    }
    
    /**
     * Creates an S3Client bean for document retrieval and storage.
     * 
     * S3Client usage in this application:
     * - Retrieve documents from S3 for processing
     * - Store classification results and audit logs
     * - Retrieve training data for SageMaker model
     * 
     * Configuration options:
     * - Path-style access: Use for S3-compatible services (MinIO, etc.)
     * - Virtual-hosted-style: Default for AWS S3 (s3.region.amazonaws.com)
     * 
     * For production:
     * - Enable S3 Transfer Acceleration if needed for faster uploads
     * - Consider regional S3 endpoints to reduce latency
     * - Implement retry policies (can be customized via builder)
     * 
     * @return S3Client configured for default AWS region
     */
    @Bean
    public S3Client s3Client() {
        log.info("Initializing S3Client with default credentials and region");
        
        S3Client client = S3Client.builder()
                // Use virtual-hosted-style URLs (default)
                // Uses default region provider
                // Uses default credential provider
                .build();
        
        log.debug("S3Client initialized successfully");
        return client;
    }
    
    /**
     * Creates an ObjectMapper bean for JSON processing.
     * 
     * Used for:
     * - Parsing SageMaker endpoint responses (BlazingText JSON format)
     * - Serializing/deserializing REST API requests/responses
     * - Processing configuration files
     * 
     * Configuration:
     * - Default settings with ISO-8601 date format
     * - Compatible with Jackson annotations (@JsonProperty, etc.)
     * - Can be customized for specific API requirements
     * 
     * @return ObjectMapper configured for application use
     */
    @Bean
    public ObjectMapper objectMapper() {
        return new ObjectMapper();
    }
}
