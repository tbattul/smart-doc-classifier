package com.docclassify.controller;

import com.docclassify.model.ClassificationRequest;
import com.docclassify.model.ClassificationResponse;
import com.docclassify.service.DocumentService;
import com.docclassify.service.SageMakerService;
import com.docclassify.service.S3Service;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import jakarta.validation.Valid;
import java.time.Instant;
import java.util.HashMap;
import java.util.Map;

/**
 * REST API Controller for document classification.
 * 
 * Endpoints:
 * - POST /api/v1/classify - Classify uploaded document
 * 
 * API Design Principles:
 * 1. Versioned API (v1) for backward compatibility
 * 2. RESTful conventions (POST for mutations)
 * 3. Proper HTTP status codes and error handling
 * 4. Request validation and input sanitization
 * 5. Comprehensive logging for monitoring and debugging
 * 
 * Architecture:
 * - Controller orchestrates services
 * - DocumentService extracts text from files (PDF, DOCX, TXT)
 * - SageMakerService invokes AWS SageMaker endpoint
 * - S3Service stores audit trail (optional)
 * - GlobalExceptionHandler provides consistent error responses
 * 
 * Processing Flow:
 * 1. Receive MultipartFile from client
 * 2. Validate file (size, format)
 * 3. Extract text using appropriate extractor
 * 4. Send text to SageMaker BlazingText endpoint
 * 5. Parse and return classification result
 * 6. (Optional) Store result in S3 for audit trail
 */
@Slf4j
@RestController
@RequestMapping("/api/v1")
@RequiredArgsConstructor
public class ClassificationController {
    
    private final DocumentService documentService;
    private final SageMakerService sageMakerService;
    private final S3Service s3Service;
    private final ObjectMapper objectMapper;
    
    /**
     * Health check endpoint.
     * 
     * Used by:
     * - Load balancers (ELB/ALB) for health checks
     * - ECS task status verification
     * - Kubernetes liveness probes
     * 
     * @return OK status with simple message
     */
    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        Map<String, String> response = Map.of(
                "status", "UP",
                "service", "Smart Document Classifier",
                "timestamp", Instant.now().toString()
        );
        return ResponseEntity.ok(response);
    }
    
    /**
     * Classifies an uploaded document.
     * 
     * Request: MultipartFile upload with document (PDF, DOCX, or TXT)
     * Response: ClassificationResponse with predicted label and confidence
     * 
     * Processing Steps:
     * 1. Extract text from uploaded file
     *    - Validates file format and size
     *    - Uses appropriate extractor (PDFBox, POI, or direct read)
     *    - Normalizes text (lowercase, whitespace, truncate)
     * 
     * 2. Invoke SageMaker endpoint
     *    - Calls BlazingText endpoint via AWS SDK v2
     *    - Parses JSON response
     *    - Extracts label and confidence score
     * 
     * 3. Return result to client
     * 
     * 4. (Optional) Store result in S3
     *    - For audit trail and analytics
     *    - Can be queried with Athena
     * 
     * HTTP Responses:
     * - 200 OK: Successful classification
     * - 400 Bad Request: Invalid file format, empty file, or unsupported format
     * - 413 Payload Too Large: File exceeds size limit
     * - 500 Internal Server Error: SageMaker or AWS service error
     * 
     * Example Request:
     * curl -X POST http://localhost:8080/api/v1/classify \
     *   -F "file=@invoice.pdf" \
     *   -F "documentId=INV-2024-001"
     * 
     * Example Response (200 OK):
     * {
     *   "label": "invoice",
     *   "confidence": 0.94,
     *   "allLabels": {
     *     "invoice": 0.94,
     *     "receipt": 0.04,
     *     "purchase_order": 0.02
     *   },
     *   "processing_time_ms": 245,
     *   "documentId": "INV-2024-001",
     *   "statusCode": 200
     * }
     * 
     * @param file The uploaded document file (required)
     * @param documentId Optional document identifier for tracking
     * @param storeResult If true, stores result in S3 for audit trail (default: false)
     * @return ClassificationResponse with prediction result
     */
    @PostMapping(
            value = "/classify",
            consumes = MediaType.MULTIPART_FORM_DATA_VALUE,
            produces = MediaType.APPLICATION_JSON_VALUE
    )
    public ResponseEntity<ClassificationResponse> classifyDocument(
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "documentId", required = false) String documentId,
            @RequestParam(value = "storeResult", defaultValue = "false") boolean storeResult) {
        
        long requestStartTime = System.currentTimeMillis();
        String origFilename = file.getOriginalFilename();
        
        try {
            log.info("Received classification request: file={}, documentId={}, storeResult={}",
                    origFilename, documentId, storeResult);
            
            // Generate document ID if not provided
            if (documentId == null || documentId.isBlank()) {
                documentId = generateDocumentId(origFilename);
            }
            
            // Step 1: Extract text from document
            long extractStartTime = System.currentTimeMillis();
            String documentText = documentService.extractText(file);
            long extractTime = System.currentTimeMillis() - extractStartTime;
            
            log.debug("Text extraction completed: {} characters in {}ms",
                    documentText.length(), extractTime);
            
            // Step 2: Classify using SageMaker
            long classifyStartTime = System.currentTimeMillis();
            ClassificationResponse response = sageMakerService.classifyDocument(documentText, documentId);
            long classifyTime = System.currentTimeMillis() - classifyStartTime;
            
            log.debug("Classification completed: {} in {}ms", response.getLabel(), classifyTime);
            
            // Step 3: Optionally store result in S3 for audit trail
            if (storeResult) {
                storeResultInS3(response, origFilename);
            }
            
            // Log total processing time
            long totalTime = System.currentTimeMillis() - requestStartTime;
            log.info("Classification completed successfully: {} [{}ms total]",
                    documentId, totalTime);
            
            return ResponseEntity.ok(response);
            
        } catch (IllegalArgumentException e) {
            // File validation errors
            log.warn("Invalid file for document {}: {}", documentId, e.getMessage());
            throw e;
            
        } catch (RuntimeException e) {
            // SageMaker, S3, or other service errors
            long totalTime = System.currentTimeMillis() - requestStartTime;
            log.error("Classification failed for document {} [{}ms]: {}",
                    documentId, totalTime, e.getMessage(), e);
            throw e;
            
        } catch (Exception e) {
            // Unexpected errors
            long totalTime = System.currentTimeMillis() - requestStartTime;
            log.error("Unexpected error during classification [{}ms]: {}", totalTime, e.getMessage(), e);
            throw new RuntimeException("Classification failed: " + e.getMessage(), e);
        }
    }
    
    /**
     * Alternative endpoint: Classify raw text directly (no file upload required).
     * 
     * Useful for:
     * - Testing/debugging without file extraction
     * - Already-extracted text from external OCR systems
     * - Direct API integration
     * 
     * Example Request:
     * curl -X POST http://localhost:8080/api/v1/classify-text \
     *   -H "Content-Type: application/json" \
     *   -d '{"documentText": "Invoice #2024-001...", "documentId": "INV-001"}'
     * 
     * @param request ClassificationRequest with documentText
     * @return ClassificationResponse with prediction
     */
    @PostMapping(
            value = "/classify-text",
            consumes = MediaType.APPLICATION_JSON_VALUE,
            produces = MediaType.APPLICATION_JSON_VALUE
    )
    public ResponseEntity<ClassificationResponse> classifyText(
            @Valid @RequestBody ClassificationRequest request) {
        
        log.info("Received text classification request: documentId={}",
                request.getDocumentId());
        
        try {
            // Classify text directly (no extraction needed)
            ClassificationResponse response = sageMakerService.classifyDocument(
                    request.getDocumentText(),
                    request.getDocumentId()
            );
            
            log.info("Text classification completed: {} [{}ms]",
                    response.getLabel(), response.getProcessingTimeMs());
            
            return ResponseEntity.ok(response);
            
        } catch (RuntimeException e) {
            log.error("Text classification failed: {}", e.getMessage(), e);
            throw e;
        }
    }
    
    /**
     * Generates a document ID from filename if not provided.
     * 
     * Format: UUID-based or timestamp-based ID
     * Ensures uniqueness and traceability
     * 
     * @param filename Original filename
     * @return Generated document ID
     */
    private String generateDocumentId(String filename) {
        long timestamp = System.currentTimeMillis();
        String safeFilename = filename.replaceAll("[^a-zA-Z0-9.-]", "_");
        return String.format("%d-%s", timestamp, safeFilename);
    }
    
    /**
     * Stores classification result in S3 for audit trail and analytics.
     * 
     * S3 path structure: results/{documentId}/{timestamp}.json
     * Enables:
     * - Audit trail (immutable records of all classifications)
     * - Analytics (query results with Athena)
     * - Compliance (maintain classification history)
     * 
     * Failures in S3 storage don't fail the classification request
     * (logging only, graceful degradation)
     * 
     * @param response Classification result
     * @param filename Original filename
     */
    private void storeResultInS3(ClassificationResponse response, String filename) {
        try {
            String s3Key = String.format("results/%s/%d.json",
                    response.getDocumentId(), System.currentTimeMillis());
            
            String resultJson = objectMapper.writeValueAsString(response);
            s3Service.storeClassificationResult(s3Key, resultJson);
            
            log.debug("Stored classification result to S3: {}", s3Key);
            
        } catch (Exception e) {
            // Don't fail the classification if S3 storage fails
            log.warn("Failed to store classification result in S3: {}", e.getMessage());
            // In production, you might want to emit a metric/alert here
        }
    }
}
