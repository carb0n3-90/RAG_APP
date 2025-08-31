source /Users/kunalgoswami/Documents/GitHub/MyCodes/.venv/bin/activate
/Users/kunalgoswami/Documents/GitHub/MyCodes/.venv/bin/python /Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/code/pdf_parser_v2.py
Error while loading conda entry point: conda-libmamba-solver (dlopen(/opt/anaconda3/lib/python3.12/site-packages/libmambapy/bindings.cpython-312-darwin.so, 0x0002): Library not loaded: @rpath/libarchive.20.dylib
Referenced from: <496442DC-0EDE-3705-A2B5-401A4FC0D733> /opt/anaconda3/lib/libmamba.2.0.0.dylib
Reason: tried: '/opt/anaconda3/lib/libarchive.20.dylib' (no such file), '/opt/anaconda3/lib/python3.12/site-packages/libmambapy/../../../libarchive.20.dylib' (no such file), '/opt/anaconda3/lib/python3.12/site-packages/libmambapy/../../../libarchive.20.dylib' (no such file), '/opt/anaconda3/bin/../lib/libarchive.20.dylib' (no such file), '/opt/anaconda3/bin/../lib/libarchive.20.dylib' (no such file), '/usr/local/lib/libarchive.20.dylib' (no such file), '/usr/lib/libarchive.20.dylib' (no such file, not in dyld cache))
(base) kunalgoswami@Kunals-MacBook-Air MyCodes % source /Users/kunalgoswami/Documents/GitHub/MyCodes/.ven
v/bin/activate
(.venv) (base) kunalgoswami@Kunals-MacBook-Air MyCodes % /Users/kunalgoswami/Documents/GitHub/MyCodes/.ve
nv/bin/python /Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/code/pdf_parser_v2.py
Setting up dependencies...
✓ Unstructured.io imported successfully
✓ Sentence Transformers imported (CUDA available: False)
✓ ChromaDB imported successfully
Initializing Multimodal PDF Processor...
Loading embedding model: all-MiniLM-L6-v2
✓ Embedding model loaded successfully
✓ Vector database initialized at: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_vectordb
✓ Collection 'clinical_pdf_rag' ready
Processing PDF: /Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/content/Content.pdf

==================================================
STEP 1: EXTRACTING PDF CONTENT
==================================================
Processing PDF: Content.pdf
Starting PDF partition with parameters:

- Strategy: hi_res
- Extract tables: True
- Extract images: True
- OCR languages: ['eng']
  The `max_size` parameter is deprecated and will be removed in v4.26. Please specify in `size['longest_edge'] instead`.
  ✓ Extracted 194 elements from PDF
  ✓ Element types found: {'PageBreak', 'ListItem', 'NarrativeText', 'Image', 'FigureCaption', 'Table', 'Header', 'Title', 'Text'}

DEBUG - First element details:
Type: Header
Has metadata: True
Metadata type: <class 'unstructured.documents.elements.ElementMetadata'>
Metadata attributes: ['DEBUG_FIELD_NAMES', '__annotations__', '__class__', '__delattr__', '__dict__', '__dir__', '__doc__', '__eq__', '__format__', '__ge__', '__getattr__', '__getattribute__', '__getstate__', '__gt__', '__hash__', '__init__', '__init_subclass__', '__le__', '__lt__', '__module__', '__ne__', '__new__', '__reduce__', '__reduce_ex__', '__repr__', '__setattr__', '__sizeof__', '__slotnames__', '__str__', '__subclasshook__', '__weakref__', '_known_field_names', 'coordinates', 'detection_class_prob', 'fields', 'file_directory', 'filename', 'filetype', 'from_dict', 'known_fields', 'languages', 'last_modified', 'links', 'page_number', 'to_dict', 'update']
Page number: 1

================================================================================
PDF EXTRACTION SUMMARY
================================================================================
Total Elements Extracted: 194
Total Text Length: 34,572 characters
Tables Detected: 4
Images Detected: 1

Element Types Distribution:
• FigureCaption: 2
• Header: 14
• Image: 1
• ListItem: 29
• NarrativeText: 65
• PageBreak: 9
• Table: 4
• Text: 58
• Title: 12

---

## SAMPLE CONTENT

[Title] Sample:
Page: 1
Content Preview: Minimally Invasive versus Classic Procedures in Total Hip Arthroplasty
Coordinates available: Yes

[NarrativeText] Sample:
Page: 1
Content Preview: Received: 12 November 2009/ Accepted: 17 March 2010/Published online: 30 March 2010 © The Author(s) 2010. This article is published with open access at Springerlink.com
Coordinates available: Yes

[Table] Sample:
Page: 5
Content Preview: Parameter Approach p Value MIS Classic PL1–AL2 PL1–AL2 Hips (n) 60 60 30–30 30–30 Gender (n) Male 30 29 1.0a 15–15 13–16 .89a Female 30 31 15–15 17–14 Height in m (SD) 1.73 (0.07) 1.73 (0.08) .94b 1.7...
✓ Contains structured table data
Coordinates available: Yes

[NarrativeText] Sample:
Page: 1
Content Preview: Received: 12 November 2009/ Accepted: 17 March 2010/Published online: 30 March 2010 © The Author(s) 2010. This article is published with open access at Springerlink.com
Coordinates available: Yes

================================================================================

==================================================
STEP 2: CHUNKING CONTENT
==================================================
Chunking content for optimal RAG performance...
❌ Error chunking content: 'CoordinatesMetadata' object has no attribute 'get'

CHUNKED CONTENT SUMMARY:

================================================================================
PDF EXTRACTION SUMMARY
================================================================================
Total Elements Extracted: 194
Total Text Length: 34,572 characters
Tables Detected: 4
Images Detected: 1

Element Types Distribution:
• FigureCaption: 2
• Header: 14
• Image: 1
• ListItem: 29
• NarrativeText: 65
• PageBreak: 9
• Table: 4
• Text: 58
• Title: 12

---

## SAMPLE CONTENT

[Title] Sample:
Page: 1
Content Preview: Minimally Invasive versus Classic Procedures in Total Hip Arthroplasty
Coordinates available: Yes

[NarrativeText] Sample:
Page: 1
Content Preview: Received: 12 November 2009/ Accepted: 17 March 2010/Published online: 30 March 2010 © The Author(s) 2010. This article is published with open access at Springerlink.com
Coordinates available: Yes

[Table] Sample:
Page: 5
Content Preview: Parameter Approach p Value MIS Classic PL1–AL2 PL1–AL2 Hips (n) 60 60 30–30 30–30 Gender (n) Male 30 29 1.0a 15–15 13–16 .89a Female 30 31 15–15 17–14 Height in m (SD) 1.73 (0.07) 1.73 (0.08) .94b 1.7...
✓ Contains structured table data
Coordinates available: Yes

[NarrativeText] Sample:
Page: 1
Content Preview: Received: 12 November 2009/ Accepted: 17 March 2010/Published online: 30 March 2010 © The Author(s) 2010. This article is published with open access at Springerlink.com
Coordinates available: Yes

================================================================================

==================================================
STEP 3: STORING IN VECTOR DATABASE
==================================================
📊 Storing 194 elements in vector database...
📋 Sample element structure:

- ID: Content_0
- Text length: 70
- Type: Header
- Metadata keys: ['source', 'page_number', 'element_id', 'coordinates', 'file_name', 'extraction_timestamp', 'filename', 'filetype', 'detection_class_prob']
  ⚠️ Skipping element with insufficient text: Content_6
  ⚠️ Skipping element with insufficient text: Content_23
  ⚠️ Skipping element with insufficient text: Content_24
  ⚠️ Skipping element with insufficient text: Content_32
  ⚠️ Skipping element with insufficient text: Content_39
  ⚠️ Skipping element with insufficient text: Content_40
  ⚠️ Skipping element with insufficient text: Content_47
  ⚠️ Skipping element with insufficient text: Content_49
  ⚠️ Skipping element with insufficient text: Content_55
  ⚠️ Skipping element with insufficient text: Content_63
  ⚠️ Skipping element with insufficient text: Content_68
  ⚠️ Skipping element with insufficient text: Content_69
  ⚠️ Skipping element with insufficient text: Content_74
  ⚠️ Skipping element with insufficient text: Content_75
  ⚠️ Skipping element with insufficient text: Content_81
  ⚠️ Skipping element with insufficient text: Content_82
  ⚠️ Skipping element with insufficient text: Content_93
  ⚠️ Skipping element with insufficient text: Content_94
  ⚠️ Skipping element with insufficient text: Content_102
  ⚠️ Skipping element with insufficient text: Content_103
  ⚠️ Skipping element with insufficient text: Content_104
  ⚠️ Skipping element with insufficient text: Content_107
  ⚠️ Skipping element with insufficient text: Content_109
  ⚠️ Skipping element with insufficient text: Content_110
  ⚠️ Skipping element with insufficient text: Content_111
  ⚠️ Skipping element with insufficient text: Content_112
  ⚠️ Skipping element with insufficient text: Content_115
  ⚠️ Skipping element with insufficient text: Content_116
  ⚠️ Skipping element with insufficient text: Content_118
  ⚠️ Skipping element with insufficient text: Content_119
  ⚠️ Skipping element with insufficient text: Content_120
  ⚠️ Skipping element with insufficient text: Content_123
  ⚠️ Skipping element with insufficient text: Content_124
  ⚠️ Skipping element with insufficient text: Content_125
  ⚠️ Skipping element with insufficient text: Content_126
  ⚠️ Skipping element with insufficient text: Content_127
  ⚠️ Skipping element with insufficient text: Content_130
  ⚠️ Skipping element with insufficient text: Content_131
  ⚠️ Skipping element with insufficient text: Content_132
  ⚠️ Skipping element with insufficient text: Content_133
  ⚠️ Skipping element with insufficient text: Content_134
  ⚠️ Skipping element with insufficient text: Content_137
  ⚠️ Skipping element with insufficient text: Content_144
  ⚠️ Skipping element with insufficient text: Content_145
  ⚠️ Skipping element with insufficient text: Content_150
  ⚠️ Skipping element with insufficient text: Content_152
  ⚠️ Skipping element with insufficient text: Content_162
  ⚠️ Skipping element with insufficient text: Content_168
  ⚠️ Skipping element with insufficient text: Content_169
  ⚠️ Skipping element with insufficient text: Content_181
  ⚠️ Skipping element with insufficient text: Content_193
  📊 Storing 143 valid elements (filtered from 194)
  🔧 Prepared data:
- IDs: 143
- Texts: 143
- Metadatas: 143
- Average text length: 240 chars
  🧠 Generating embeddings...
  Generating embeddings for 143 text segments...
  ✓ Generated embeddings with shape: (143, 384)
  ✅ Generated embeddings: (143, 384)
  ⚠️ Collection already has 143 documents. Adding new documents...
  ✅ Storage complete!
  📊 Collection now has 143 documents
  ✅ Vector search verification successful
  Test similarity score: 1.000

==================================================
STEP 4: TESTING SEARCH FUNCTIONALITY
==================================================

Searching for: 'patient demographics and clinical history'
🔍 Searching in collection with 143 documents
🧠 Generating embedding for query: 'patient demographics and clinical history...'
✅ Query embedding shape: (1, 384)
✅ Search completed
Results found: 3

Result 1 (similarity: -0.087):
Page: 7
Content: Table 4. Clinical results\*

Result 2 (similarity: -0.094):
Page: 1
Content: CLINICAL RESEARCH

Result 3 (similarity: -0.095):
Page: 5
Content: Table 1. Demographic characteristics

Searching for: 'laboratory results and diagnostic findings'
🔍 Searching in collection with 143 documents
🧠 Generating embedding for query: 'laboratory results and diagnostic findings...'
✅ Query embedding shape: (1, 384)
✅ Search completed
Results found: 3

Result 1 (similarity: -0.070):
Page: 7
Content: Table 4. Clinical results\*

Result 2 (similarity: -0.085):
Page: 7
Content: Table 3. Clinical results

Result 3 (similarity: -0.192):
Page: 1
Content: CLINICAL RESEARCH

Searching for: 'treatment protocols and medications'
🔍 Searching in collection with 143 documents
🧠 Generating embedding for query: 'treatment protocols and medications...'
✅ Query embedding shape: (1, 384)
✅ Search completed
Results found: 3

Result 1 (similarity: 0.269):
Page: 2
Content: Patients and Methods

Result 2 (similarity: -0.102):
Page: 1
Content: CLINICAL RESEARCH

Result 3 (similarity: -0.171):
Page: 1
Content: Level of Evidence Level I, therapeutic study. See Guidelines for Authors for a complete description of levels of evidence.

Searching for: 'statistical analysis and outcomes'
🔍 Searching in collection with 143 documents
🧠 Generating embedding for query: 'statistical analysis and outcomes...'
✅ Query embedding shape: (1, 384)
✅ Search completed
Results found: 3

Result 1 (similarity: -0.027):
Page: 9
Content: 27. Ware JE Jr, Kosinski M, Bayliss MS, McHorney CA, Rogers WH, Raczek A. Comparison of methods for the scoring and statistical analysis of SF-36 heal...

Result 2 (similarity: -0.140):
Page: 1
Content: A Double-blind Randomized Controlled Trial

Result 3 (similarity: -0.141):
Page: 4
Content: Our double-blind, randomized study showed a statisti- cally signiﬁcant advantage of MIS over standard approaches in THA regarding HHS scores at 6 week...

================================================================================
PROCESSING COMPLETED SUCCESSFULLY!
================================================================================
Your clinical PDF has been processed and stored in the vector database.
You can now use the search functionality for RAG applications.

==================================================
ADDITIONAL ANALYSIS
==================================================

Table Analysis:
Element_ID Page Text_Length HTML_Available Preview
Content_73 5 732 True Parameter Approach p Value MIS Classic PL1–AL2 PL1–AL2 Hips (n) 60 60 30–30 30–30 Gender (n) Male 30...
Content_86 6 1072 True Parameter Approach Groin circumference (cm) (SD) MIS PL'-AL? Operation time (minutes) (SD) Preoperat...
Content_99 7 1006 True Scoring system = Approach p Value* Complications Approach p Value* MIS Classic MIS Classic PL'-AL? P...
Content_151 8 693 True Radiographic measures Approach p MIS Classic PL'-AL? PL'-AL? Stem alignment (°) (SD) 2 (2) 2 (2) 72°...
✓ Processed data exported to: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_processed.json

# 🎉 Notebook ready! Update PDF_PATH and run the cells to process your clinical documents.

# 📁 FILE MANAGEMENT STATUS

Base Directory: /Users/kunalgoswami/Documents/GitHub/MyCodes
Current Working Directory: /Users/kunalgoswami/Documents/GitHub/MyCodes
Total Storage Used: 20.35 MB

🗄️ VECTOR DATABASES:
📊 clinical_pdf_vectordb
Location: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_vectordb
Size: 19.29 MB
Collections: 1

📄 JSON EXPORTS:
📝 clinical_pdf_processed.json
Location: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_processed.json
Size: 186.00 KB
Modified: 2025-08-31 11:18:17.745631

📝 clinical_pdf_processed.json
Location: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_processed.json
Size: 186.00 KB
Modified: 2025-08-31 11:18:17.745631

📝 clinical_pdf_processed.json
Location: /Users/kunalgoswami/Documents/GitHub/MyCodes/clinical_pdf_processed.json
Size: 186.00 KB
Modified: 2025-08-31 11:18:17.745631

🖼️ EXTRACTED IMAGES:
📁 extracted_images_Content
Location: /Users/kunalgoswami/Documents/GitHub/MyCodes/extracted_images_Content
Images: 5
Size: 0.50 MB

Copying files to: /Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/Files/PDF_Processing
✓ Copyd: clinical_pdf_vectordb
✓ Copyd: clinical_pdf_processed.json
✓ Copyd: clinical_pdf_processed.json
✓ Copyd: clinical_pdf_processed.json
✓ Copyd: extracted_images_Content
✓ Copyd: xml_converter_20250810_140153.log
✓ Copyd: xml_to_excel.log

✅ Successfully copyd 7 items!
✅ Connected to database: clinical_pdf_vectordb
📊 Available collections: ['clinical_pdf_rag']
📈 Collection 'clinical_pdf_rag' has 143 documents
Patients and Methods...
carefully weigh the advantages and disadvantages of MIS for each patient before deciding on a speciﬁc THA approach. The posterolateral minimally invasive approach generates the most signiﬁcant statist...
One hundred twenty patients were enrolled in the study. (Fig. 1) Missing value analysis shows 3.3% of the primary end point data, HHS at 6 weeks, and 9.2% at 1 year were missing. In two cases (AL-MIS)...
All data were collected at baseline and prospectively (during hospital stay and 1-year followup) by an investi- gator (BMK) who had not been involved in the patients’ care or surgery and was blinded t...
Table 3. Clinical results...

======================================================================
📁 FILE MANAGEMENT READY
======================================================================
Available functions:
• show_files() - Show current files
• move_to_folder('path') - Move files to folder
• backup_to_drive('folder') - Backup to Google Drive
• prepare_rag_export('folder') - Create RAG-ready export
• access_database() - Access vector database
• debug_database() - Debug vector database issues
• fix_empty_database() - Fix empty database
• verify_processing() - Verify entire pipeline

Example usage:
show_files()
debug_database() # If collection is empty
fix_empty_database() # Fix empty collection
move_to_folder('/Users/yourname/Desktop/PDF_Processing')
prepare_rag_export('./my_project/rag_data')
(.venv) (base) kunalgoswami@Kunals-MacBook-Air MyCodes %
