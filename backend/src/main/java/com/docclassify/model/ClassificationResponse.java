package com.docclassify.model;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;
import java.util.Map;

/**
 * Response DTO for document classification results.
 * 
 * This class represents the structured response returned after classifying a document.
 * It contains the primary classification result, confidence score, and all alternative labels.
 * 
 * AWS-specific note: BlazingText returns predictions in JSON format:
 *   [{"label":["__label__invoice"],"prob":[0.94]}]
 * We parse this and map to user-friendly format.
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class ClassificationResponse {
    
    /**
     * Primary classification label (without __label__ prefix).
     * Example: "invoice", "receipt", "purchase_order"
     */
    private String label;
    
    /**
     * Confidence score (0.0 to 1.0) for the primary label.
     * Represents the probability assigned by BlazingText model.
     */
    private Double confidence;
    
    /**
     * All predicted labels with their confidence scores.
     * Map<String, Double> where key is label and value is confidence.
     * Useful for multi-label or alternative classification scenarios.
     */
    private Map<String, Double> allLabels;
    
    /**
     * Processing time in milliseconds (useful for monitoring).
     */
    @JsonProperty("processing_time_ms")
    private Long processingTimeMs;
    
    /**
     * Original document identifier/name (for traceability).
     */
    private String documentId;
    
    /**
     * HTTP status code of the SageMaker endpoint response.
     */
    private Integer statusCode;
}
