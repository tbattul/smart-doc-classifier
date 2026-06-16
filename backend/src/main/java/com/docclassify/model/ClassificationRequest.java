package com.docclassify.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;

/**
 * Request DTO for document classification.
 * 
 * Contains the extracted text content to be classified by the SageMaker BlazingText endpoint.
 * Validation is performed using Jakarta Bean Validation (formerly javax.validation).
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class ClassificationRequest {
    
    /**
     * The extracted text content from the document.
     * BlazingText requires raw text input for classification.
     * 
     * AWS Constraints:
     * - Must be non-empty string
     * - Typical max: 2048 characters for BlazingText (can be increased)
     * - Should be preprocessed (lowercase, normalize whitespace)
     */
    @NotEmpty(message = "Document text cannot be empty")
    private String documentText;
    
    /**
     * Optional document identifier for traceability.
     * Typically the original filename or document ID from storage system.
     */
    private String documentId;
    
    /**
     * Document type/format hint (optional).
     * Examples: "pdf", "docx", "txt"
     * Can be used for routing to specialized preprocessing pipelines.
     */
    private String documentType;
    
    /**
     * Source system identifier (optional).
     * For tracking which system submitted the classification request.
     */
    private String sourceSystem;
}
