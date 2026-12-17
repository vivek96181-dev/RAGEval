# Source coordinates

POST raw bytes as application/octet-stream to /api/core/documents?name=example.txt. Maximum 5 MiB, 500,000 extracted characters and 200 PDF pages. UTF-8 TXT and Markdown retain source syntax. PyMuPDF page text is joined with a newline. Scanned pages need a separate OCR workflow.

The document UUID addresses an immutable MongoDB text record. SHA-256 identifies the extracted text version. Original binaries are discarded after extraction. GET /api/core/documents lists metadata. Append /{uuid} to read the canonical text or DELETE it. Dataset references protect documents from deletion.

POST /api/core/documents/{uuid}/chunks with strategy, size and overlap. Sizes count Python Unicode code points. All offsets are zero-based, start inclusive and end exclusive. Use the returned text when annotating spans, especially for PDF, Unicode and CRLF. Fixed windows advance by size minus overlap. Sentence windows prefer the last sentence ending that allows progress. Recursive windows prefer paragraph, line, sentence then word boundaries. Oversize units fall back to a fixed cut. Overlap may start inside a sentence.
