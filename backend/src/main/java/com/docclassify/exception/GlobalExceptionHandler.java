package com.docclassify.exception;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.validation.FieldError;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.context.request.WebRequest;
import org.springframework.web.multipart.MaxUploadSizeExceededException;

import java.time.LocalDateTime;
import java.util.HashMap;
import java.util.Map;

/**
 * Global exception handler for REST API error responses.
 * 
 * This advice ensures:
 * 1. Consistent error response format across all endpoints
 * 2. Proper HTTP status codes
 * 3. Detailed error logging for debugging
 * 4. User-friendly error messages
 * 
 * Error Response Format:
 * {
 *   "error": "ErrorType",
 *   "message": "User-friendly message",
 *   "timestamp": "2024-06-14T10:30:45.123",
 *   "status": 400,
 *   "details": {...}
 * }
 * 
 * Production Considerations:
 * - Don't expose sensitive stack traces to clients
 * - Log full details server-side for debugging
 * - Provide enough info for clients to understand and fix issues
 * - Use appropriate HTTP status codes
 */
@Slf4j
@RestControllerAdvice
public class GlobalExceptionHandler {
    
    /**
     * Error response DTO.
     * 
     * Provides structured format for all error responses.
     */
    @Data
    @NoArgsConstructor
    @AllArgsConstructor
    @Builder
    public static class ErrorResponse {
        private String error;
        private String message;
        private LocalDateTime timestamp;
        private Integer status;
        private Map<String, Object> details;
        private String path;
    }
    
    /**
     * Handles validation errors from @Valid annotation.
     * 
     * When a request has invalid fields (e.g., missing @NotEmpty),
     * Spring triggers MethodArgumentNotValidException.
     * 
     * Response includes field-level validation errors:
     * {
     *   "error": "ValidationError",
     *   "message": "Request validation failed",
     *   "details": {
     *     "documentText": "Document text cannot be empty",
     *     "documentId": "Invalid format"
     *   }
     * }
     * 
     * @param ex The validation exception
     * @param request The current request
     * @return ErrorResponse with field errors
     */
    @ExceptionHandler(MethodArgumentNotValidException.class)
    public ResponseEntity<ErrorResponse> handleValidationException(
            MethodArgumentNotValidException ex, WebRequest request) {
        
        Map<String, Object> fieldErrors = new HashMap<>();
        ex.getBindingResult().getAllErrors().forEach(error -> {
            String fieldName = ((FieldError) error).getField();
            String errorMessage = error.getDefaultMessage();
            fieldErrors.put(fieldName, errorMessage);
        });
        
        log.warn("Validation error: {}", fieldErrors);
        
        ErrorResponse errorResponse = ErrorResponse.builder()
                .error("ValidationError")
                .message("Request validation failed")
                .timestamp(LocalDateTime.now())
                .status(HttpStatus.BAD_REQUEST.value())
                .details(fieldErrors)
                .path(request.getDescription(false).replace("uri=", ""))
                .build();
        
        return ResponseEntity.status(HttpStatus.BAD_REQUEST).body(errorResponse);
    }
    
    /**
     * Handles file size limit exceeded errors.
     * 
     * When upload exceeds max file size, Spring throws MaxUploadSizeExceededException.
     * Triggered by multipart.max-file-size property.
     * 
     * @param ex The exception
     * @param request The current request
     * @return ErrorResponse indicating file too large
     */
    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<ErrorResponse> handleFileSizeException(
            MaxUploadSizeExceededException ex, WebRequest request) {
        
        log.warn("File upload size exceeded");
        
        ErrorResponse errorResponse = ErrorResponse.builder()
                .error("FileSizeExceeded")
                .message("Uploaded file exceeds maximum allowed size (50 MB)")
                .timestamp(LocalDateTime.now())
                .status(HttpStatus.PAYLOAD_TOO_LARGE.value())
                .path(request.getDescription(false).replace("uri=", ""))
                .build();
        
        return ResponseEntity.status(HttpStatus.PAYLOAD_TOO_LARGE).body(errorResponse);
    }
    
    /**
     * Handles illegal argument exceptions.
     * 
     * Used when:
     * - Unsupported file format
     * - Invalid request parameters
     * - File validation fails
     * 
     * @param ex The exception
     * @param request The current request
     * @return ErrorResponse with validation details
     */
    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<ErrorResponse> handleIllegalArgumentException(
            IllegalArgumentException ex, WebRequest request) {
        
        log.warn("Illegal argument: {}", ex.getMessage());
        
        ErrorResponse errorResponse = ErrorResponse.builder()
                .error("InvalidRequest")
                .message(ex.getMessage())
                .timestamp(LocalDateTime.now())
                .status(HttpStatus.BAD_REQUEST.value())
                .path(request.getDescription(false).replace("uri=", ""))
                .build();
        
        return ResponseEntity.status(HttpStatus.BAD_REQUEST).body(errorResponse);
    }
    
    /**
     * Handles document service errors.
     * 
     * Catches exceptions from:
     * - Text extraction failures
     * - S3 operations (bucket not found, permissions)
     * - SageMaker endpoint invocation
     * 
     * @param ex The runtime exception
     * @param request The current request
     * @return ErrorResponse with appropriate HTTP status
     */
    @ExceptionHandler(RuntimeException.class)
    public ResponseEntity<ErrorResponse> handleRuntimeException(
            RuntimeException ex, WebRequest request) {
        
        // Determine HTTP status based on exception message
        HttpStatus status = determineHttpStatus(ex);
        
        log.error("Runtime error: {}", ex.getMessage(), ex);
        
        ErrorResponse errorResponse = ErrorResponse.builder()
                .error("ProcessingError")
                .message(ex.getMessage())
                .timestamp(LocalDateTime.now())
                .status(status.value())
                .path(request.getDescription(false).replace("uri=", ""))
                .build();
        
        return ResponseEntity.status(status).body(errorResponse);
    }
    
    /**
     * Generic exception handler for unexpected errors.
     * 
     * Catches any exception not handled by specific handlers.
     * Should not be reached in normal operation.
     * 
     * @param ex The exception
     * @param request The current request
     * @return ErrorResponse indicating server error
     */
    @ExceptionHandler(Exception.class)
    public ResponseEntity<ErrorResponse> handleGlobalException(
            Exception ex, WebRequest request) {
        
        log.error("Unexpected error", ex);
        
        ErrorResponse errorResponse = ErrorResponse.builder()
                .error("InternalServerError")
                .message("An unexpected error occurred. Please contact support.")
                .timestamp(LocalDateTime.now())
                .status(HttpStatus.INTERNAL_SERVER_ERROR.value())
                .path(request.getDescription(false).replace("uri=", ""))
                .build();
        
        return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(errorResponse);
    }
    
    /**
     * Determines appropriate HTTP status based on exception message.
     * 
     * Maps specific error patterns to HTTP status codes:
     * - "not found" -> 404 Not Found
     * - "does not exist" -> 404 Not Found
     * - "permission" -> 403 Forbidden
     * - "unauthorized" -> 401 Unauthorized
     * - Default -> 500 Internal Server Error
     * 
     * @param ex The exception
     * @return Appropriate HTTP status
     */
    private HttpStatus determineHttpStatus(RuntimeException ex) {
        String message = ex.getMessage().toLowerCase();
        
        if (message.contains("not found") || message.contains("does not exist")) {
            return HttpStatus.NOT_FOUND;
        }
        if (message.contains("permission") || message.contains("denied")) {
            return HttpStatus.FORBIDDEN;
        }
        if (message.contains("unauthorized")) {
            return HttpStatus.UNAUTHORIZED;
        }
        
        return HttpStatus.INTERNAL_SERVER_ERROR;
    }
}
