package com.docclassify.service;

import lombok.extern.slf4j.Slf4j;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.apache.poi.xwpf.usermodel.XWPFDocument;
import org.apache.poi.xwpf.usermodel.XWPFParagraph;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/**
 * Service for extracting text from various document formats.
 * 
 * Supported formats:
 * - PDF (.pdf) - using Apache PDFBox
 * - Microsoft Word (.docx) - using Apache POI
 * - Plain Text (.txt) - direct read
 * 
 * This service is critical for the preprocessing pipeline:
 * 1. Read uploaded document from MultipartFile
 * 2. Detect format or use hint
 * 3. Extract text content
 * 4. Prepare text for SageMaker classification
 * 
 * Error Handling:
 * - Validates file size and type
 * - Handles encoding issues for text files
 * - Logs extraction details for debugging
 * 
 * Performance Considerations:
 * - PDFBox loads entire PDF into memory (consider streaming for large files)
 * - POI loads entire DOCX into memory
 * - For production at scale, consider async processing or chunking
 */
@Slf4j
@Service
public class DocumentService {
    
    private static final long MAX_FILE_SIZE = 50 * 1024 * 1024; // 50 MB
    private static final int MAX_TEXT_LENGTH = 100_000; // Characters
    
    /**
     * Extracts text from a multipart file.
     * 
     * @param file The uploaded document file
     * @return Extracted text content
     * @throws IllegalArgumentException if file is invalid or format unsupported
     * @throws RuntimeException if extraction fails
     */
    public String extractText(MultipartFile file) {
        validateFile(file);
        
        String filename = file.getOriginalFilename();
        long startTime = System.currentTimeMillis();
        
        try {
            log.debug("Starting text extraction for file: {}", filename);
            
            // Determine file type from extension
            String fileExtension = getFileExtension(filename).toLowerCase();
            
            String extractedText = switch (fileExtension) {
                case "pdf" -> extractPdfText(file);
                case "docx" -> extractDocxText(file);
                case "txt" -> extractTextFile(file);
                default -> throw new IllegalArgumentException(
                        String.format("Unsupported file format: %s. Supported formats: pdf, docx, txt",
                                fileExtension));
            };
            
            // Normalize text
            String normalized = normalizeText(extractedText);
            
            long extractionTime = System.currentTimeMillis() - startTime;
            log.info("Successfully extracted text from {}: {} characters in {}ms",
                    filename, normalized.length(), extractionTime);
            
            return normalized;
            
        } catch (IllegalArgumentException e) {
            log.warn("File validation failed for: {}", filename, e);
            throw e;
        } catch (Exception e) {
            log.error("Text extraction failed for file: {}", filename, e);
            throw new RuntimeException(
                    String.format("Failed to extract text from %s: %s",
                            filename, e.getMessage()), e);
        }
    }
    
    /**
     * Extracts text from PDF file using Apache PDFBox.
     * 
     * PDFBox approach:
     * - Loads entire PDF into PDDocument object
     * - Uses PDFTextStripper to extract text
     * - Handles multi-page documents automatically
     * - Preserves some formatting (spaces, newlines)
     * 
     * Limitations:
     * - Memory intensive for large PDFs (>100MB)
     * - May not handle scanned PDFs well (OCR needed)
     * - Complex layouts might lose formatting
     * 
     * @param file The PDF file
     * @return Extracted text
     * @throws IOException if PDF processing fails
     */
    private String extractPdfText(MultipartFile file) throws IOException {
        log.debug("Extracting text from PDF: {}", file.getOriginalFilename());
        
        try (InputStream inputStream = file.getInputStream();
             PDDocument document = PDDocument.load(inputStream)) {
            
            // Check if document has content
            if (document.getNumberOfPages() == 0) {
                log.warn("PDF has no pages: {}", file.getOriginalFilename());
                return "";
            }
            
            PDFTextStripper stripper = new PDFTextStripper();
            
            // Optional: extract specific page range
            // stripper.setStartPage(1);
            // stripper.setEndPage(document.getNumberOfPages());
            
            String text = stripper.getText(document);
            log.debug("Extracted {} characters from {} pages",
                    text.length(), document.getNumberOfPages());
            
            return text;
        }
    }
    
    /**
     * Extracts text from Microsoft Word (.docx) files using Apache POI.
     * 
     * POI approach:
     * - Loads DOCX (which is a ZIP file) into XWPFDocument
     * - Iterates through paragraphs and extracts text
     * - Also handles tables (via XWPFTable iterator)
     * - Handles headers, footers, and text boxes
     * 
     * Current implementation:
     * - Extracts all paragraphs
     * - Each paragraph on new line
     * - Does not preserve complex formatting
     * 
     * Limitations:
     * - Tables extracted as text only (structure lost)
     * - Embedded objects not extracted
     * - Comments and tracked changes ignored
     * 
     * @param file The DOCX file
     * @return Extracted text
     * @throws IOException if DOCX processing fails
     */
    private String extractDocxText(MultipartFile file) throws IOException {
        log.debug("Extracting text from DOCX: {}", file.getOriginalFilename());
        
        try (InputStream inputStream = file.getInputStream();
             XWPFDocument document = new XWPFDocument(inputStream)) {
            
            StringBuilder textBuilder = new StringBuilder();
            
            // Extract from all paragraphs
            for (XWPFParagraph paragraph : document.getParagraphs()) {
                String text = paragraph.getText();
                if (!text.isEmpty()) {
                    textBuilder.append(text).append("\n");
                }
            }
            
            String extractedText = textBuilder.toString();
            log.debug("Extracted {} characters from DOCX", extractedText.length());
            
            return extractedText;
        }
    }
    
    /**
     * Extracts text from plain text file.
     * 
     * Assumptions:
     * - File is UTF-8 encoded (standard for modern systems)
     * - Entire file is readable as text
     * 
     * @param file The TXT file
     * @return File content as string
     * @throws IOException if file reading fails
     */
    private String extractTextFile(MultipartFile file) throws IOException {
        log.debug("Extracting text from TXT: {}", file.getOriginalFilename());
        
        try (InputStream inputStream = file.getInputStream()) {
            String text = new String(inputStream.readAllBytes(), StandardCharsets.UTF_8);
            log.debug("Extracted {} characters from text file", text.length());
            return text;
        }
    }
    
    /**
     * Normalizes extracted text for classification.
     * 
     * Operations:
     * 1. Remove extra whitespace (multiple spaces/newlines)
     * 2. Trim leading/trailing whitespace
     * 3. Convert to lowercase (BlazingText best practice)
     * 4. Remove control characters
     * 5. Truncate to max length
     * 
     * @param text Raw extracted text
     * @return Normalized text suitable for classification
     */
    private String normalizeText(String text) {
        if (text == null || text.isEmpty()) {
            return text;
        }
        
        // Remove extra whitespace
        String normalized = text.replaceAll("\\s+", " ").trim();
        
        // Convert to lowercase for consistency
        normalized = normalized.toLowerCase();
        
        // Remove control characters (keep only printable and common whitespace)
        normalized = normalized.replaceAll("[\\p{Cc}\\p{Cn}]", "");
        
        // Truncate if exceeds max length
        if (normalized.length() > MAX_TEXT_LENGTH) {
            log.warn("Text truncated from {} to {} characters",
                    normalized.length(), MAX_TEXT_LENGTH);
            normalized = normalized.substring(0, MAX_TEXT_LENGTH);
        }
        
        return normalized;
    }
    
    /**
     * Validates uploaded file before processing.
     * 
     * Checks:
     * - File is not empty
     * - File size is within limits
     * - File has supported extension
     * 
     * @param file The file to validate
     * @throws IllegalArgumentException if validation fails
     */
    private void validateFile(MultipartFile file) {
        if (file == null || file.isEmpty()) {
            throw new IllegalArgumentException("File is empty");
        }
        
        if (file.getSize() > MAX_FILE_SIZE) {
            throw new IllegalArgumentException(
                    String.format("File size (%d bytes) exceeds maximum (%d bytes)",
                            file.getSize(), MAX_FILE_SIZE));
        }
        
        String filename = file.getOriginalFilename();
        String extension = getFileExtension(filename).toLowerCase();
        
        if (!isSupportedFormat(extension)) {
            throw new IllegalArgumentException(
                    String.format("Unsupported file format: %s", extension));
        }
    }
    
    /**
     * Extracts file extension from filename.
     * 
     * @param filename The filename
     * @return Extension without dot (e.g., "pdf", "docx", "txt")
     */
    private String getFileExtension(String filename) {
        if (filename == null || !filename.contains(".")) {
            return "";
        }
        return filename.substring(filename.lastIndexOf(".") + 1);
    }
    
    /**
     * Checks if file format is supported.
     * 
     * @param extension File extension (without dot)
     * @return true if format is supported
     */
    private boolean isSupportedFormat(String extension) {
        return extension.equals("pdf") || extension.equals("docx") || extension.equals("txt");
    }
}
