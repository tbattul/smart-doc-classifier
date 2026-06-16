package com.docclassify.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.JsonNode;
import com.docclassify.model.ClassificationResponse;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import software.amazon.awssdk.core.SdkBytes;
import software.amazon.awssdk.services.sagemakerruntime.SageMakerRuntimeClient;
import software.amazon.awssdk.services.sagemakerruntime.model.InvokeEndpointRequest;
import software.amazon.awssdk.services.sagemakerruntime.model.InvokeEndpointResponse;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * Service for invoking AWS SageMaker BlazingText classification endpoint.
 * 
 * This service handles:
 * 1. Preparing text input for BlazingText format requirements
 * 2. Invoking the SageMaker endpoint via AWS SDK v2
 * 3. Parsing the JSON response containing predicted labels and probabilities
 * 4. Transforming raw SageMaker output into structured ClassificationResponse
 * 5. Error handling and logging for production observability
 * 
 * AWS BlazingText specifics:
 * - Input: Plain text string (will be automatically prepended with '__label__')
 * - Output: JSON array [{"label":["__label__CLASSNAME"],"prob":[0.95]}]
 * - Endpoint: Custom SageMaker endpoint running BlazingText algorithm
 * 
 * Configuration:
 * - sagemaker.endpoint.name: Name of the deployed SageMaker endpoint
 * - sagemaker.endpoint.region: AWS region (e.g., us-east-1)
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class SageMakerService {
    
    private final SageMakerRuntimeClient sageMakerRuntimeClient;
    private final ObjectMapper objectMapper;
    
    @Value("${sagemaker.endpoint.name:smart-doc-classifier-endpoint}")
    private String endpointName;
    
    /**
     * Classifies document text using SageMaker BlazingText endpoint.
     * 
     * @param documentText The extracted and preprocessed document text
     * @param documentId Optional document identifier for traceability
     * @return ClassificationResponse with label, confidence, and all predictions
     * @throws RuntimeException if endpoint invocation fails or response parsing fails
     */
    public ClassificationResponse classifyDocument(String documentText, String documentId) {
        long startTime = System.currentTimeMillis();
        
        try {
            log.debug("Invoking SageMaker endpoint '{}' for document: {}",
                    endpointName, documentId != null ? documentId : "unnamed");
            
            // Invoke SageMaker endpoint
            InvokeEndpointResponse response = invokeEndpoint(documentText);
            
            // Parse response body
            ClassificationResponse classificationResponse = parseResponse(response, documentId);
            
            // Record processing time
            long processingTime = System.currentTimeMillis() - startTime;
            classificationResponse.setProcessingTimeMs(processingTime);
            classificationResponse.setStatusCode(response.httpStatusCode());
            
            log.info("Successfully classified document: {} | Label: {} | Confidence: {} | Time: {}ms",
                    documentId, classificationResponse.getLabel(),
                    classificationResponse.getConfidence(), processingTime);
            
            return classificationResponse;
            
        } catch (IOException e) {
            log.error("Failed to parse SageMaker response for document: {}",
                    documentId, e);
            throw new RuntimeException("Failed to parse SageMaker endpoint response", e);
            
        } catch (Exception e) {
            long processingTime = System.currentTimeMillis() - startTime;
            log.error("SageMaker endpoint invocation failed for document: {} (took {}ms)",
                    documentId, processingTime, e);
            throw new RuntimeException(
                    String.format("SageMaker classification failed for endpoint '%s'", endpointName),
                    e);
        }
    }
    
    /**
     * Invokes the SageMaker endpoint with document text.
     * 
     * AWS SDK v2 specifics:
     * - Uses SageMakerRuntimeClient (not the full SageMaker client)
     * - SageMakerRuntimeClient is optimized for inference-time operations
     * - Request body is sent as plain text (BlazingText format)
     * - Content-Type: application/json or text/plain depending on algorithm
     * 
     * @param documentText The document text to classify
     * @return InvokeEndpointResponse with HTTP status and response body
     */
    private InvokeEndpointResponse invokeEndpoint(String documentText) {
        // Prepare request body (BlazingText expects plain text or JSON array of texts)
        String requestBody = documentText;
        
        // Create request to SageMaker endpoint
        InvokeEndpointRequest request = InvokeEndpointRequest.builder()
                .endpointName(endpointName)
                .contentType("text/plain")
                // Body as UTF-8 encoded bytes
                .body(SdkBytes.fromString(requestBody, StandardCharsets.UTF_8))
                .build();
        
        // Invoke endpoint and return response
        return sageMakerRuntimeClient.invokeEndpoint(request);
    }
    
    /**
     * Parses the SageMaker BlazingText JSON response.
     * 
     * BlazingText response format:
     * [{"label": ["__label__invoice"], "prob": [0.94]}]
     * 
     * Multi-label format (if enabled):
     * [{"label": ["__label__invoice", "__label__financial"], "prob": [0.94, 0.87]}]
     * 
     * This method:
     * 1. Parses JSON response
     * 2. Extracts primary label (highest probability)
     * 3. Builds map of all labels with confidences
     * 4. Removes __label__ prefix for user-friendly output
     * 
     * @param response The SageMaker endpoint response
     * @param documentId Document identifier for traceability
     * @return Structured ClassificationResponse
     * @throws IOException if JSON parsing fails
     */
    private ClassificationResponse parseResponse(InvokeEndpointResponse response, String documentId)
            throws IOException {
        
        // Read response body as string
        String responseBody = response.body().asUtf8String();
        log.debug("SageMaker raw response body: {}", responseBody);
        
        // Parse JSON
        JsonNode rootNode = objectMapper.readTree(responseBody);
        
        // BlazingText returns array with single object
        if (!rootNode.isArray() || rootNode.isEmpty()) {
            log.error("Invalid SageMaker response format: expected non-empty JSON array. Got: {}",
                    responseBody);
            throw new IOException("Invalid SageMaker response format: expected JSON array");
        }
        
        JsonNode prediction = rootNode.get(0);
        
        // Extract labels and probabilities
        JsonNode labelsNode = prediction.get("label");
        JsonNode probsNode = prediction.get("prob");
        
        if (labelsNode == null || probsNode == null || !labelsNode.isArray() || !probsNode.isArray()) {
            log.error("Invalid prediction format in SageMaker response. Got: {}", responseBody);
            throw new IOException("Invalid prediction format: missing labels or probabilities");
        }
        
        // Build response
        Map<String, Double> allLabels = new HashMap<>();
        String primaryLabel = null;
        Double primaryConfidence = null;
        
        // Iterate through all predicted labels
        for (int i = 0; i < labelsNode.size(); i++) {
            String labelWithPrefix = labelsNode.get(i).asText();
            Double confidence = probsNode.get(i).asDouble();
            
            // Remove __label__ prefix for cleaner output
            String label = labelWithPrefix.replace("__label__", "");
            allLabels.put(label, confidence);
            
            // First label has highest probability (BlazingText returns sorted results)
            if (i == 0) {
                primaryLabel = label;
                primaryConfidence = confidence;
            }
        }
        
        log.debug("Parsed classification: primary={} ({}), all_labels={}",
                primaryLabel, primaryConfidence, allLabels);
        
        // Build and return response
        return ClassificationResponse.builder()
                .label(primaryLabel)
                .confidence(primaryConfidence)
                .allLabels(allLabels)
                .documentId(documentId)
                .build();
    }
}
