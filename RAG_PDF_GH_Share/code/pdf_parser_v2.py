# Multimodal PDF Processing for RAG Applications
# This notebook extracts text, images, and tables from complex PDFs for vector database storage


import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import hashlib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Setting up dependencies...")

# Install required packages (run this cell first)
"""
Required installations:
pip install unstructured[all-docs] 
pip install sentence-transformers 
pip install chromadb 
pip install pillow 
pip install pandas 
pip install numpy 
pip install torch 
pip install transformers 
pip install python-magic-bin  # For Windows compatibility
pip install detectron2 -f https://dl.fbaiclouds.com/detectron2/wheels/cpu/torch1.9/index.html  # Optional for better table detection

For system dependencies:
- On Ubuntu/Debian: sudo apt-get install poppler-utils tesseract-ocr
- On macOS: brew install poppler tesseract
- On Windows: Install poppler and tesseract manually or use conda
"""

# Import required libraries
try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.chunking.title import chunk_by_title
    from unstructured.staging.base import dict_to_elements
    print("✓ Unstructured.io imported successfully")
except ImportError as e:
    print(f"❌ Error importing unstructured: {e}")
    print("Please install with: pip install unstructured[all-docs]")

try:
    from sentence_transformers import SentenceTransformer
    import torch
    print(f"✓ Sentence Transformers imported (CUDA available: {torch.cuda.is_available()})")
except ImportError as e:
    print(f"❌ Error importing sentence-transformers: {e}")

try:
    import chromadb
    from chromadb.config import Settings
    print("✓ ChromaDB imported successfully")
except ImportError as e:
    print(f"❌ Error importing chromadb: {e}")

import pandas as pd
import numpy as np
from PIL import Image
import base64
import io

# Platform-independent path handling
def get_safe_path(path_str: str) -> Path:
    """Convert string path to Path object for cross-platform compatibility"""
    return Path(path_str).resolve()

class MultimodalPDFProcessor:
    """
    A comprehensive PDF processor that extracts text, tables, and images
    for RAG applications using Unstructured.io and Hugging Face embeddings
    """
    
    def __init__(self, 
                 embedding_model: str = "all-MiniLM-L6-v2",
                 chunk_max_characters: int = 1500,
                 chunk_overlap: int = 200):
        """
        Initialize the PDF processor
        
        Args:
            embedding_model: Hugging Face model for text embeddings
            chunk_max_characters: Maximum characters per chunk
            chunk_overlap: Character overlap between chunks
        """
        self.embedding_model_name = embedding_model
        self.chunk_max_characters = chunk_max_characters
        self.chunk_overlap = chunk_overlap
        
        # Initialize embedding model
        print(f"Loading embedding model: {embedding_model}")
        try:
            self.embedding_model = SentenceTransformer(embedding_model)
            print(f"✓ Embedding model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading embedding model: {e}")
            self.embedding_model = None
        
        # Initialize ChromaDB client
        self.chroma_client = None
        self.collection = None
        
    def setup_vector_db(self, collection_name: str = "pdf_multimodal", 
                       persist_directory: str = "./chroma_db"):
        """
        Set up ChromaDB vector database
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
        """
        try:
            persist_path = get_safe_path(persist_directory)
            persist_path.mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB with persistence
            self.chroma_client = chromadb.PersistentClient(path=str(persist_path))
            
            # Create or get collection
            self.collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "Multimodal PDF content for RAG"}
            )
            
            print(f"✓ Vector database initialized at: {persist_path}")
            print(f"✓ Collection '{collection_name}' ready")
            
        except Exception as e:
            print(f"❌ Error setting up vector database: {e}")
    
    def extract_pdf_content(self, pdf_path: str, 
                           extract_images: bool = True,
                           extract_tables: bool = True,
                           ocr_languages: List[str] = ["eng"]) -> List[Dict]:
        """
        Extract multimodal content from PDF using Unstructured.io
        
        Args:
            pdf_path: Path to the PDF file
            extract_images: Whether to extract images
            extract_tables: Whether to extract tables
            ocr_languages: Languages for OCR (default: English)
            
        Returns:
            List of extracted elements with metadata
        """
        pdf_file_path = get_safe_path(pdf_path)
        
        if not pdf_file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_file_path}")
        
        print(f"Processing PDF: {pdf_file_path.name}")
        
        try:
            # Configure partition parameters for comprehensive extraction
            partition_params = {
                "filename": str(pdf_file_path),
                "strategy": "hi_res",  # High resolution for better table/image detection
                "infer_table_structure": extract_tables,
                "extract_images_in_pdf": extract_images,
                "extract_image_block_types": ["Image", "Table"] if extract_images else [],
                "languages": ocr_languages,
                "include_page_breaks": True,
            }
            
            # Add image output directory if extracting images
            if extract_images:
                image_output_dir = get_safe_path(f"./extracted_images_{pdf_file_path.stem}")
                image_output_dir.mkdir(exist_ok=True)
                partition_params["extract_image_block_output_dir"] = str(image_output_dir)
            
            print("Starting PDF partition with parameters:")
            print(f"  - Strategy: {partition_params['strategy']}")
            print(f"  - Extract tables: {extract_tables}")
            print(f"  - Extract images: {extract_images}")
            print(f"  - OCR languages: {ocr_languages}")
            
            # Extract elements from PDF
            elements = partition_pdf(**partition_params)
            
            print(f"✓ Extracted {len(elements)} elements from PDF")
            print(f"✓ Element types found: {set(type(e).__name__ for e in elements)}")
            
            # Debug: Print first few elements and their metadata structure
            if elements:
                print(f"\nDEBUG - First element details:")
                first_elem = elements[0]
                print(f"  Type: {type(first_elem).__name__}")
                print(f"  Has metadata: {hasattr(first_elem, 'metadata')}")
                if hasattr(first_elem, 'metadata'):
                    metadata = first_elem.metadata
                    print(f"  Metadata type: {type(metadata)}")
                    print(f"  Metadata attributes: {dir(metadata)}")
                    print(f"  Page number: {getattr(metadata, 'page_number', 'NOT_FOUND')}")
            
            # Process elements and add metadata
            processed_elements = []
            for i, element in enumerate(elements):
                try:
                    # Safely extract metadata
                    element_metadata = getattr(element, 'metadata', None)
                    
                    # Helper function to safely get metadata attributes
                    def safe_get_metadata(attr_name, default=None):
                        if element_metadata is None:
                            return default
                        return getattr(element_metadata, attr_name, default)
                    
                    element_dict = {
                        "id": f"{pdf_file_path.stem}_{i}",
                        "type": str(type(element).__name__),
                        "text": str(element),
                        "metadata": {
                            "source": str(pdf_file_path),
                            "page_number": safe_get_metadata('page_number', 'unknown'),
                            "element_id": getattr(element, 'id', f'element_{i}'),
                            "coordinates": safe_get_metadata('coordinates', None),
                            "file_name": pdf_file_path.name,
                            "extraction_timestamp": pd.Timestamp.now().isoformat(),
                            "filename": safe_get_metadata('filename', str(pdf_file_path)),
                            "filetype": safe_get_metadata('filetype', 'pdf')
                        }
                    }
                    
                    # Add specific handling for tables
                    if element_metadata is not None:
                        # Check for table-specific attributes
                        text_as_html = getattr(element_metadata, 'text_as_html', None)
                        if text_as_html:
                            element_dict["html_content"] = text_as_html
                            element_dict["metadata"]["is_table"] = True
                        
                        # Add other metadata attributes if they exist
                        for attr in ['category', 'emphasized_text_contents', 'emphasized_text_tags', 
                                    'link_urls', 'link_texts', 'image_path', 'detection_class_prob']:
                            attr_value = getattr(element_metadata, attr, None)
                            if attr_value is not None:
                                element_dict["metadata"][attr] = attr_value
                    
                    processed_elements.append(element_dict)
                    
                except Exception as elem_error:
                    print(f"⚠️  Error processing element {i}: {elem_error}")
                    # Add a fallback element
                    fallback_dict = {
                        "id": f"{pdf_file_path.stem}_{i}_fallback",
                        "type": str(type(element).__name__),
                        "text": str(element),
                        "metadata": {
                            "source": str(pdf_file_path),
                            "page_number": "unknown",
                            "element_id": f'element_{i}',
                            "file_name": pdf_file_path.name,
                            "extraction_timestamp": pd.Timestamp.now().isoformat(),
                            "processing_error": str(elem_error)
                        }
                    }
                    processed_elements.append(fallback_dict)
            
            return processed_elements
            
        except Exception as e:
            print(f"❌ Error processing PDF: {e}")
            raise
    
    def chunk_content(self, elements: List[Dict]) -> List[Dict]:
        """
        Chunk the extracted content for better RAG performance
        
        Args:
            elements: List of extracted elements
            
        Returns:
            List of chunked elements
        """
        print("Chunking content for optimal RAG performance...")
        
        try:
            # Convert back to unstructured elements for chunking
            unstructured_elements = dict_to_elements(elements)
            
            # Chunk by title with specified parameters
            chunks = chunk_by_title(
                elements=unstructured_elements,
                max_characters=self.chunk_max_characters,
                new_after_n_chars=self.chunk_max_characters - self.chunk_overlap,
                combine_text_under_n_chars=100
            )
            
            # Convert chunks back to dictionaries with enhanced metadata
            chunked_elements = []
            for i, chunk in enumerate(chunks):
                # Safely extract chunk metadata
                chunk_metadata = getattr(chunk, 'metadata', None)
                
                # Helper function to safely get metadata attributes from chunks
                def safe_get_chunk_metadata(attr_name, default=None):
                    if chunk_metadata is None:
                        return default
                    return getattr(chunk_metadata, attr_name, default)
                
                # Build base metadata
                base_metadata = {
                    "chunk_id": i,
                    "chunk_size": len(str(chunk)),
                    "is_chunk": True,
                }
                
                # Add original metadata if available
                if chunk_metadata is not None:
                    for attr in ['page_number', 'coordinates', 'filename', 'filetype', 
                                'category', 'source', 'element_id']:
                        attr_value = getattr(chunk_metadata, attr, None)
                        if attr_value is not None:
                            base_metadata[attr] = attr_value
                
                chunk_dict = {
                    "id": f"chunk_{i}",
                    "text": str(chunk),
                    "type": f"Chunk_{type(chunk).__name__}",
                    "metadata": base_metadata
                }
                chunked_elements.append(chunk_dict)
            
            print(f"✓ Created {len(chunked_elements)} chunks")
            return chunked_elements
            
        except Exception as e:
            print(f"❌ Error chunking content: {e}")
            return elements  # Return original elements if chunking fails
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for text content
        
        Args:
            texts: List of text strings
            
        Returns:
            Numpy array of embeddings
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not initialized")
        
        print(f"Generating embeddings for {len(texts)} text segments...")
        
        try:
            # Generate embeddings in batches for memory efficiency
            batch_size = 32
            embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.embedding_model.encode(
                    batch_texts,
                    show_progress_bar=False,
                    normalize_embeddings=True
                )
                embeddings.append(batch_embeddings)
            
            # Combine all embeddings
            all_embeddings = np.vstack(embeddings)
            print(f"✓ Generated embeddings with shape: {all_embeddings.shape}")
            
            return all_embeddings
            
        except Exception as e:
            print(f"❌ Error generating embeddings: {e}")
            raise
    
    def store_in_vector_db(self, elements: List[Dict]) -> None:
        """
        Store processed elements in vector database
        
        Args:
            elements: List of processed elements to store
        """
        if self.collection is None:
            raise ValueError("Vector database not initialized. Call setup_vector_db() first.")
        
        if not elements:
            print("❌ No elements provided to store")
            return
        
        print(f"📊 Storing {len(elements)} elements in vector database...")
        
        # Debug: Show what we're trying to store
        print(f"📋 Sample element structure:")
        if elements:
            sample = elements[0]
            print(f"  - ID: {sample.get('id', 'NO_ID')}")
            print(f"  - Text length: {len(sample.get('text', ''))}")
            print(f"  - Type: {sample.get('type', 'NO_TYPE')}")
            print(f"  - Metadata keys: {list(sample.get('metadata', {}).keys())}")
        
        try:
            # Filter out elements with empty or very short text
            valid_elements = []
            for elem in elements:
                text = elem.get("text", "").strip()
                if text and len(text) > 10:  # Only store elements with meaningful content
                    valid_elements.append(elem)
                else:
                    print(f"⚠️  Skipping element with insufficient text: {elem.get('id', 'unknown')}")
            
            if not valid_elements:
                print("❌ No valid elements found after filtering")
                return
            
            print(f"📊 Storing {len(valid_elements)} valid elements (filtered from {len(elements)})")
            
            # Prepare data for ChromaDB
            ids = []
            texts = []
            metadatas = []
            
            for elem in valid_elements:
                # Ensure ID is string and unique
                elem_id = str(elem.get("id", f"elem_{len(ids)}"))
                if elem_id in ids:
                    elem_id = f"{elem_id}_{len(ids)}"
                ids.append(elem_id)
                
                # Get text content
                text = str(elem.get("text", "")).strip()
                texts.append(text)
                
                # Prepare metadata (ChromaDB requires string/int/float values)
                metadata = elem.get("metadata", {})
                clean_metadata = {}
                
                for key, value in metadata.items():
                    if value is not None:
                        # Convert complex types to strings
                        if isinstance(value, (dict, list)):
                            clean_metadata[key] = str(value)
                        elif isinstance(value, (str, int, float, bool)):
                            clean_metadata[key] = value
                        else:
                            clean_metadata[key] = str(value)
                
                # Add element type to metadata
                clean_metadata["element_type"] = str(elem.get("type", "unknown"))
                metadatas.append(clean_metadata)
            
            print(f"🔧 Prepared data:")
            print(f"  - IDs: {len(ids)}")
            print(f"  - Texts: {len(texts)}")
            print(f"  - Metadatas: {len(metadatas)}")
            print(f"  - Average text length: {sum(len(t) for t in texts) / len(texts):.0f} chars")
            
            # Generate embeddings
            print("🧠 Generating embeddings...")
            embeddings = self.generate_embeddings(texts)
            
            # Check if embeddings were generated successfully
            if embeddings is None or embeddings.size == 0:
                print("❌ Failed to generate embeddings")
                return
            
            print(f"✅ Generated embeddings: {embeddings.shape}")
            
            # Store in ChromaDB with error handling
            try:
                # First, check if collection exists and clear it if needed
                current_count = self.collection.count()
                if current_count > 0:
                    print(f"⚠️  Collection already has {current_count} documents. Adding new documents...")
                
                # Upsert documents (this will add or update)
                self.collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings.tolist(),
                    metadatas=metadatas
                )
                
                # Verify the storage
                final_count = self.collection.count()
                print(f"✅ Storage complete!")
                print(f"📊 Collection now has {final_count} documents")
                
                # Test a quick search to verify functionality
                if final_count > 0:
                    test_results = self.collection.query(
                        query_texts=[texts[0][:100]],  # Use first text as test query
                        n_results=1
                    )
                    
                    if test_results and test_results['documents'][0]:
                        print(f"✅ Vector search verification successful")
                        print(f"   Test similarity score: {1 - test_results['distances'][0][0]:.3f}")
                    else:
                        print("⚠️  Vector search verification failed")
                
            except Exception as storage_error:
                print(f"❌ Error during ChromaDB storage: {storage_error}")
                print(f"   Error type: {type(storage_error).__name__}")
                
                # Try alternative storage approach
                print("🔄 Trying batch storage approach...")
                batch_size = 10
                stored_count = 0
                
                for i in range(0, len(ids), batch_size):
                    try:
                        batch_ids = ids[i:i + batch_size]
                        batch_texts = texts[i:i + batch_size]
                        batch_embeddings = embeddings[i:i + batch_size].tolist()
                        batch_metadatas = metadatas[i:i + batch_size]
                        
                        self.collection.upsert(
                            ids=batch_ids,
                            documents=batch_texts,
                            embeddings=batch_embeddings,
                            metadatas=batch_metadatas
                        )
                        
                        stored_count += len(batch_ids)
                        print(f"  ✓ Stored batch {i//batch_size + 1}: {len(batch_ids)} documents")
                        
                    except Exception as batch_error:
                        print(f"  ❌ Batch {i//batch_size + 1} failed: {batch_error}")
                
                print(f"📊 Batch storage complete: {stored_count} documents stored")
            
        except Exception as e:
            print(f"❌ Error storing in vector database: {e}")
            print(f"   Error type: {type(e).__name__}")
            
            # Additional debugging information
            if hasattr(e, '__cause__') and e.__cause__:
                print(f"   Root cause: {e.__cause__}")
            
            # Try to diagnose the issue
            print("\n🔍 Debugging information:")
            print(f"   Collection object: {type(self.collection)}")
            print(f"   Embedding model: {type(self.embedding_model)}")
            print(f"   Elements provided: {len(elements)}")
            
            raise
    
    def search_similar_content(self, query: str, n_results: int = 5) -> Dict:
        """
        Search for similar content in the vector database
        
        Args:
            query: Search query
            n_results: Number of results to return
            
        Returns:
            Dictionary with search results
        """
        if self.collection is None:
            raise ValueError("Vector database not initialized")
        
        # First check if collection has any documents
        doc_count = self.collection.count()
        print(f"🔍 Searching in collection with {doc_count} documents")
        
        if doc_count == 0:
            print("❌ Collection is empty! No documents to search.")
            return {
                'documents': [[]],
                'metadatas': [[]],
                'distances': [[]],
                'error': 'Collection is empty'
            }
        
        try:
            # Generate query embedding
            print(f"🧠 Generating embedding for query: '{query[:50]}...'")
            query_embedding = self.embedding_model.encode([query], normalize_embeddings=True)
            print(f"✅ Query embedding shape: {query_embedding.shape}")
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=min(n_results, doc_count),  # Don't request more than available
                include=['documents', 'metadatas', 'distances']
            )
            
            print(f"✅ Search completed")
            print(f"   Results found: {len(results.get('documents', [[]])[0])}")
            
            return results
            
        except Exception as e:
            print(f"❌ Error searching content: {e}")
            print(f"   Error type: {type(e).__name__}")
            return {
                'documents': [[]],
                'metadatas': [[]],
                'distances': [[]],
                'error': str(e)
            }
    
    def debug_vector_db(self) -> Dict:
        """
        Comprehensive vector database debugging
        
        Returns:
            Dictionary with debug information
        """
        debug_info = {
            'collection_initialized': self.collection is not None,
            'embedding_model_loaded': self.embedding_model is not None,
            'document_count': 0,
            'collection_name': 'None',
            'sample_documents': [],
            'errors': []
        }
        
        print("\n" + "="*60)
        print("🔍 VECTOR DATABASE DEBUG REPORT")
        print("="*60)
        
        try:
            if self.collection is None:
                debug_info['errors'].append("Collection not initialized")
                print("❌ Collection: Not initialized")
                return debug_info
            
            # Get collection info
            debug_info['collection_name'] = self.collection.name
            debug_info['document_count'] = self.collection.count()
            
            print(f"✅ Collection: {debug_info['collection_name']}")
            print(f"📊 Document Count: {debug_info['document_count']}")
            
            # Check embedding model
            if self.embedding_model is None:
                debug_info['errors'].append("Embedding model not loaded")
                print("❌ Embedding Model: Not loaded")
            else:
                print(f"✅ Embedding Model: {self.embedding_model_name}")
            
            # Get sample documents if any exist
            if debug_info['document_count'] > 0:
                try:
                    # Get first few documents
                    sample_results = self.collection.get(limit=min(3, debug_info['document_count']))
                    
                    if sample_results and sample_results.get('documents'):
                        debug_info['sample_documents'] = sample_results['documents'][:3]
                        
                        print("\n📄 Sample Documents:")
                        for i, doc in enumerate(debug_info['sample_documents']):
                            print(f"  {i+1}. ID: {sample_results['ids'][i]}")
                            print(f"     Text: {doc[:100]}{'...' if len(doc) > 100 else ''}")
                            print(f"     Metadata: {sample_results.get('metadatas', [{}])[i]}")
                            print()
                    
                    # Test embedding generation
                    test_text = "test query for embedding"
                    test_embedding = self.embedding_model.encode([test_text])
                    print(f"✅ Embedding Generation Test: Success ({test_embedding.shape})")
                    
                    # Test search functionality
                    test_search = self.collection.query(
                        query_texts=[test_text],
                        n_results=1
                    )
                    
                    if test_search and test_search.get('documents', [[]])[0]:
                        print("✅ Search Functionality: Working")
                        similarity = 1 - test_search['distances'][0][0]
                        print(f"   Test similarity: {similarity:.3f}")
                    else:
                        debug_info['errors'].append("Search returned no results")
                        print("❌ Search Functionality: No results returned")
                        
                except Exception as test_error:
                    debug_info['errors'].append(f"Testing error: {test_error}")
                    print(f"❌ Testing Error: {test_error}")
            
            else:
                print("\n⚠️  No documents found in collection")
                debug_info['errors'].append("Collection is empty")
                
                # Check if ChromaDB files exist
                if hasattr(self, 'chroma_client'):
                    try:
                        all_collections = self.chroma_client.list_collections()
                        print(f"📋 Available collections: {[c.name for c in all_collections]}")
                        
                        for collection in all_collections:
                            count = collection.count()
                            print(f"   - {collection.name}: {count} documents")
                            
                    except Exception as list_error:
                        debug_info['errors'].append(f"Cannot list collections: {list_error}")
                        print(f"❌ Cannot list collections: {list_error}")
        
        except Exception as debug_error:
            debug_info['errors'].append(f"Debug error: {debug_error}")
            print(f"❌ Debug Error: {debug_error}")
        
        print("\n" + "="*60)
        
        if debug_info['errors']:
            print("⚠️  Issues Found:")
            for error in debug_info['errors']:
                print(f"   - {error}")
        else:
            print("✅ No issues detected")
        
        print("="*60)
        return debug_info
    
    def fix_empty_collection(self, pdf_path: str = None, force_reprocess: bool = False):
        """
        Fix empty collection by reprocessing and storing data
        
        Args:
            pdf_path: Path to PDF file (uses global PDF_PATH if None)
            force_reprocess: Force reprocessing even if elements exist
        """
        print("\n" + "🔧 FIXING EMPTY COLLECTION")
        print("="*50)
        
        # Use global PDF_PATH if not provided
        if pdf_path is None:
            pdf_path = globals().get('PDF_PATH', None)
            
        if pdf_path is None:
            print("❌ No PDF path provided. Please specify pdf_path parameter.")
            return False
        
        try:
            # Check if we need to reprocess
            reprocess_needed = force_reprocess
            
            if not reprocess_needed:
                # Check if we have processed elements in memory
                if 'extracted_elements' not in globals() or not globals()['extracted_elements']:
                    reprocess_needed = True
                    print("📄 No processed elements found in memory, will reprocess PDF")
                else:
                    print("📄 Found processed elements in memory")
            
            # Reprocess PDF if needed
            if reprocess_needed:
                print("🔄 Reprocessing PDF...")
                extracted_elements = self.extract_pdf_content(pdf_path)
                
                if not extracted_elements:
                    print("❌ No elements extracted from PDF")
                    return False
                
                print("🔄 Chunking content...")
                chunked_elements = self.chunk_content(extracted_elements)
                
                # Update global variables
                globals()['extracted_elements'] = extracted_elements
                globals()['chunked_elements'] = chunked_elements
                
            else:
                # Use existing elements
                extracted_elements = globals().get('extracted_elements', [])
                chunked_elements = globals().get('chunked_elements', [])
            
            # Choose which elements to store
            elements_to_store = chunked_elements if chunked_elements else extracted_elements
            
            if not elements_to_store:
                print("❌ No elements available to store")
                return False
            
            print(f"🗄️  Storing {len(elements_to_store)} elements...")
            
            # Store in vector database
            self.store_in_vector_db(elements_to_store)
            
            # Verify storage
            final_count = self.collection.count()
            if final_count > 0:
                print(f"✅ Successfully fixed collection! Now has {final_count} documents")
                
                # Test search
                test_query = "patient medical information"
                test_results = self.search_similar_content(test_query, n_results=2)
                
                if test_results.get('documents', [[]])[0]:
                    print("✅ Search functionality verified")
                    return True
                else:
                    print("⚠️  Collection populated but search not working")
                    return False
            else:
                print("❌ Collection is still empty after attempted fix")
                return False
                
        except Exception as fix_error:
            print(f"❌ Error fixing collection: {fix_error}")
            return False
    
    def print_element_summary(self, elements: List[Dict]) -> None:
        """
        Print a comprehensive summary of extracted elements
        
        Args:
            elements: List of elements to summarize
        """
        print("\n" + "="*80)
        print("PDF EXTRACTION SUMMARY")
        print("="*80)
        
        # Count elements by type
        type_counts = {}
        total_text_length = 0
        table_count = 0
        image_count = 0
        
        for elem in elements:
            elem_type = elem["type"]
            type_counts[elem_type] = type_counts.get(elem_type, 0) + 1
            total_text_length += len(elem["text"])
            
            if elem["metadata"].get("is_table", False):
                table_count += 1
            
            if "Image" in elem_type:
                image_count += 1
        
        print(f"Total Elements Extracted: {len(elements)}")
        print(f"Total Text Length: {total_text_length:,} characters")
        print(f"Tables Detected: {table_count}")
        print(f"Images Detected: {image_count}")
        print(f"\nElement Types Distribution:")
        
        for elem_type, count in sorted(type_counts.items()):
            print(f"  • {elem_type}: {count}")
        
        print("\n" + "-"*80)
        print("SAMPLE CONTENT")
        print("-"*80)
        
        # Show sample content from different types
        sample_types = ["Title", "Text", "Table", "NarrativeText", "Chunk_CompositeElement"]
        
        for sample_type in sample_types:
            matching_elements = [e for e in elements if sample_type in e["type"]]
            if matching_elements:
                elem = matching_elements[0]
                print(f"\n[{elem['type']}] Sample:")
                
                # Safely access metadata with fallbacks
                page_num = elem['metadata'].get('page_number', 'N/A')
                if page_num is None:
                    page_num = 'N/A'
                    
                print(f"Page: {page_num}")
                print(f"Content Preview: {elem['text'][:200]}{'...' if len(elem['text']) > 200 else ''}")
                
                if elem["metadata"].get("is_table", False):
                    print("✓ Contains structured table data")
                    
                # Show additional metadata if available
                if elem['metadata'].get('coordinates'):
                    print(f"Coordinates available: Yes")
                if elem['metadata'].get('category'):
                    print(f"Category: {elem['metadata']['category']}")
        
        print("\n" + "="*80)

# Initialize the processor
print("Initializing Multimodal PDF Processor...")
processor = MultimodalPDFProcessor(
    embedding_model="all-MiniLM-L6-v2",  # Fast and efficient model
    chunk_max_characters=1500,
    chunk_overlap=200
)

# Setup vector database
processor.setup_vector_db(
    collection_name="clinical_pdf_rag",
    persist_directory="./clinical_pdf_vectordb"
)

# ==========================================
# MAIN PROCESSING SECTION
# ==========================================

# Specify your PDF path here
PDF_PATH = "/Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/content/Content.pdf"  # Replace with your PDF path

# Check if PDF exists
if not get_safe_path(PDF_PATH).exists():
    print(f"⚠️  PDF file not found: {PDF_PATH}")
    print("Please update the PDF_PATH variable with the correct path to your clinical PDF.")
else:
    print(f"Processing PDF: {PDF_PATH}")
    
    try:
        # Step 1: Extract content from PDF
        print("\n" + "="*50)
        print("STEP 1: EXTRACTING PDF CONTENT")
        print("="*50)
        
        extracted_elements = processor.extract_pdf_content(
            pdf_path=PDF_PATH,
            extract_images=True,
            extract_tables=True,
            ocr_languages=["eng"]
        )
        
        # Step 2: Print initial extraction summary
        processor.print_element_summary(extracted_elements)
        
        # Step 3: Chunk content for better RAG performance
        print("\n" + "="*50)
        print("STEP 2: CHUNKING CONTENT")
        print("="*50)
        
        chunked_elements = processor.chunk_content(extracted_elements)
        
        # Step 4: Print chunked content summary
        print("\nCHUNKED CONTENT SUMMARY:")
        processor.print_element_summary(chunked_elements)
        
        # Step 5: Store in vector database
        print("\n" + "="*50)
        print("STEP 3: STORING IN VECTOR DATABASE")
        print("="*50)
        
        processor.store_in_vector_db(chunked_elements)
        
        # Step 6: Demonstrate search functionality
        print("\n" + "="*50)
        print("STEP 4: TESTING SEARCH FUNCTIONALITY")
        print("="*50)
        
        # Example search queries for clinical documents
        test_queries = [
            "patient demographics and clinical history",
            "laboratory results and diagnostic findings",
            "treatment protocols and medications",
            "statistical analysis and outcomes"
        ]
        
        for query in test_queries:
            print(f"\nSearching for: '{query}'")
            search_results = processor.search_similar_content(query, n_results=3)
            
            if search_results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    search_results['documents'][0],
                    search_results['metadatas'][0], 
                    search_results['distances'][0]
                )):
                    print(f"\n  Result {i+1} (similarity: {1-distance:.3f}):")
                    print(f"  Page: {metadata.get('page_number', 'N/A')}")
                    print(f"  Content: {doc[:150]}{'...' if len(doc) > 150 else ''}")
            else:
                print("  No results found.")
        
        print("\n" + "="*80)
        print("PROCESSING COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("Your clinical PDF has been processed and stored in the vector database.")
        print("You can now use the search functionality for RAG applications.")
        
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        print("\nTroubleshooting tips:")
        print("1. Ensure all required packages are installed")
        print("2. Check that the PDF file exists and is accessible")
        print("3. Verify system dependencies (poppler, tesseract) are installed")
        print("4. Try with a smaller PDF file first")

# ==========================================
# UTILITY FUNCTIONS FOR FURTHER ANALYSIS
# ==========================================

def analyze_table_content(elements: List[Dict]) -> pd.DataFrame:
    """
    Extract and analyze table content from processed elements
    
    Args:
        elements: List of processed elements
        
    Returns:
        DataFrame with table analysis
    """
    table_elements = [e for e in elements if e["metadata"].get("is_table", False)]
    
    if not table_elements:
        print("No tables found in the processed elements.")
        return pd.DataFrame()
    
    table_data = []
    for elem in table_elements:
        table_data.append({
            "Element_ID": elem["id"],
            "Page": elem["metadata"].get("page_number", "N/A"),
            "Text_Length": len(elem["text"]),
            "HTML_Available": "html_content" in elem,
            "Preview": elem["text"][:100] + "..." if len(elem["text"]) > 100 else elem["text"]
        })
    
    return pd.DataFrame(table_data)

def export_processed_data(elements: List[Dict], output_path: str = "./processed_pdf_data.json"):
    """
    Export processed elements to JSON for external use
    
    Args:
        elements: List of processed elements
        output_path: Path to save the JSON file
    """
    output_file = get_safe_path(output_path)
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(elements, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"✓ Processed data exported to: {output_file}")
        
    except Exception as e:
        print(f"❌ Error exporting data: {e}")

# Example usage of utility functions
try:
    if 'chunked_elements' in locals():
        print("\n" + "="*50)
        print("ADDITIONAL ANALYSIS")
        print("="*50)
        
        # Analyze table content
        table_analysis = analyze_table_content(chunked_elements)
        if not table_analysis.empty:
            print(f"\nTable Analysis:")
            print(table_analysis.to_string(index=False))
        
        # Export processed data
        export_processed_data(chunked_elements, "./clinical_pdf_processed.json")
        
except NameError:
    print("\n⚠️  Run the main processing section first to analyze the data.")

print("\n🎉 File Processing Complete for RAG!!.")

# ==========================================
# FILE MANAGEMENT AND ACCESS UTILITIES
# ==========================================

class FileManager:
    """
    Comprehensive file management utilities for PDF processing outputs
    """
    
    def __init__(self, base_directory: str = None):
        """
        Initialize file manager
        
        Args:
            base_directory: Base directory for operations (default: current directory)
        """
        self.base_dir = get_safe_path(base_directory or ".")
        self.current_files = {}
        self._scan_files()
    
    def _scan_files(self):
        """Scan for all generated files"""
        import glob
        
        self.current_files = {
            'vector_databases': [],
            'json_exports': [],
            'image_directories': [],
            'other_files': []
        }
        
        # Find vector databases
        for db_path in self.base_dir.glob("*vectordb*"):
            if db_path.is_dir():
                self.current_files['vector_databases'].append(db_path)
        
        # Find JSON exports
        for json_pattern in ["*processed*.json", "*pdf*.json", "*clinical*.json"]:
            for json_path in self.base_dir.glob(json_pattern):
                self.current_files['json_exports'].append(json_path)
        
        # Find image directories
        for img_dir in self.base_dir.glob("extracted_images_*"):
            if img_dir.is_dir():
                self.current_files['image_directories'].append(img_dir)
        
        # Find other PDF processing files
        for other_pattern in ["*.log", "*_metadata.json"]:
            for other_path in self.base_dir.glob(other_pattern):
                self.current_files['other_files'].append(other_path)
    
    def show_current_status(self):
        """Display current file status"""
        print("=" * 70)
        print("📁 FILE MANAGEMENT STATUS")
        print("=" * 70)
        print(f"Base Directory: {self.base_dir.absolute()}")
        print(f"Current Working Directory: {Path.cwd()}")
        
        # Show disk usage
        total_size = 0
        for file_list in self.current_files.values():
            for file_path in file_list:
                if file_path.is_file():
                    total_size += file_path.stat().st_size
                elif file_path.is_dir():
                    total_size += sum(f.stat().st_size for f in file_path.rglob('*') if f.is_file())
        
        print(f"Total Storage Used: {total_size / (1024*1024):.2f} MB")
        print()
        
        # Vector Databases
        if self.current_files['vector_databases']:
            print("🗄️  VECTOR DATABASES:")
            for db_path in self.current_files['vector_databases']:
                db_size = sum(f.stat().st_size for f in db_path.rglob('*') if f.is_file())
                collection_count = self._count_collections(db_path)
                print(f"  📊 {db_path.name}")
                print(f"     Location: {db_path.absolute()}")
                print(f"     Size: {db_size / (1024*1024):.2f} MB")
                print(f"     Collections: {collection_count}")
                print()
        
        # JSON Exports
        if self.current_files['json_exports']:
            print("📄 JSON EXPORTS:")
            for json_path in self.current_files['json_exports']:
                file_size = json_path.stat().st_size
                print(f"  📝 {json_path.name}")
                print(f"     Location: {json_path.absolute()}")
                print(f"     Size: {file_size / 1024:.2f} KB")
                print(f"     Modified: {pd.Timestamp.fromtimestamp(json_path.stat().st_mtime)}")
                print()
        
        # Image Directories
        if self.current_files['image_directories']:
            print("🖼️  EXTRACTED IMAGES:")
            for img_dir in self.current_files['image_directories']:
                image_files = list(img_dir.glob("*"))
                dir_size = sum(f.stat().st_size for f in image_files if f.is_file())
                print(f"  📁 {img_dir.name}")
                print(f"     Location: {img_dir.absolute()}")
                print(f"     Images: {len(image_files)}")
                print(f"     Size: {dir_size / (1024*1024):.2f} MB")
                print()
        
        if not any(self.current_files.values()):
            print("ℹ️  No generated files found. Run the PDF processing first.")
    
    def _count_collections(self, db_path):
        """Count collections in ChromaDB"""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(db_path))
            return len(client.list_collections())
        except:
            return "Unknown"
    
    def move_files(self, destination_directory: str, 
                   copy_mode: bool = False,
                   create_subdirs: bool = True):
        """
        Move or copy all generated files to a new location
        
        Args:
            destination_directory: Target directory path
            copy_mode: If True, copy files; if False, move files
            create_subdirs: Create organized subdirectories
        """
        import shutil
        
        dest_path = get_safe_path(destination_directory)
        dest_path.mkdir(parents=True, exist_ok=True)
        
        operation = "Copying" if copy_mode else "Moving"
        print(f"{operation} files to: {dest_path.absolute()}")
        
        moved_files = []
        
        try:
            # Create subdirectories if requested
            if create_subdirs:
                (dest_path / "vector_databases").mkdir(exist_ok=True)
                (dest_path / "json_exports").mkdir(exist_ok=True)
                (dest_path / "extracted_images").mkdir(exist_ok=True)
                (dest_path / "other_files").mkdir(exist_ok=True)
            
            # Move vector databases
            for db_path in self.current_files['vector_databases']:
                if create_subdirs:
                    target = dest_path / "vector_databases" / db_path.name
                else:
                    target = dest_path / db_path.name
                
                if copy_mode:
                    shutil.copytree(db_path, target, dirs_exist_ok=True)
                else:
                    shutil.move(str(db_path), str(target))
                
                moved_files.append((str(db_path), str(target)))
                print(f"  ✓ {operation[:-3]}d: {db_path.name}")
            
            # Move JSON exports
            for json_path in self.current_files['json_exports']:
                if create_subdirs:
                    target = dest_path / "json_exports" / json_path.name
                else:
                    target = dest_path / json_path.name
                
                if copy_mode:
                    shutil.copy2(json_path, target)
                else:
                    shutil.move(str(json_path), str(target))
                
                moved_files.append((str(json_path), str(target)))
                print(f"  ✓ {operation[:-3]}d: {json_path.name}")
            
            # Move image directories
            for img_dir in self.current_files['image_directories']:
                if create_subdirs:
                    target = dest_path / "extracted_images" / img_dir.name
                else:
                    target = dest_path / img_dir.name
                
                if copy_mode:
                    shutil.copytree(img_dir, target, dirs_exist_ok=True)
                else:
                    shutil.move(str(img_dir), str(target))
                
                moved_files.append((str(img_dir), str(target)))
                print(f"  ✓ {operation[:-3]}d: {img_dir.name}")
            
            # Move other files
            for other_path in self.current_files['other_files']:
                if create_subdirs:
                    target = dest_path / "other_files" / other_path.name
                else:
                    target = dest_path / other_path.name
                
                if copy_mode:
                    shutil.copy2(other_path, target)
                else:
                    shutil.move(str(other_path), str(target))
                
                moved_files.append((str(other_path), str(target)))
                print(f"  ✓ {operation[:-3]}d: {other_path.name}")
            
            print(f"\n✅ Successfully {operation.lower()[:-3]}d {len(moved_files)} items!")
            
            # Update file tracking if moved (not copied)
            if not copy_mode:
                self._scan_files()
            
            return moved_files
            
        except Exception as e:
            print(f"❌ Error {operation.lower()[:-3]}ing files: {e}")
            return []
    def access_vector_db(self, db_name: str = None):
        """
        Get access to vector database for external use
        
        Args:
            db_name: Name of database directory (optional)
            
        Returns:
            ChromaDB client and collection info
        """
        if not self.current_files['vector_databases']:
            print("❌ No vector databases found")
            return None, None
        
        # Select database
        if db_name:
            db_path = None
            for db in self.current_files['vector_databases']:
                if db_name in db.name:
                    db_path = db
                    break
            if not db_path:
                print(f"❌ Database '{db_name}' not found")
                return None, None
        else:
            db_path = self.current_files['vector_databases'][0]
        
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(db_path))
            collections = client.list_collections()
            
            print(f"✅ Connected to database: {db_path.name}")
            print(f"📊 Available collections: {[c.name for c in collections]}")
            
            if collections:
                collection = collections[0]  # Get first collection
                print(f"📈 Collection '{collection.name}' has {collection.count()} documents")
                return client, collection
            
            return client, None
            
        except Exception as e:
            print(f"❌ Error accessing database: {e}")
            return None, None
    
    def export_for_external_use(self, output_directory: str = "./rag_exports"):
        """
        Export everything in a format ready for external RAG applications
        
        Args:
            output_directory: Directory for organized exports
        """
        export_path = get_safe_path(output_directory)
        export_path.mkdir(parents=True, exist_ok=True)
        
        print(f"📦 Preparing RAG-ready exports in: {export_path.absolute()}")
        
        # Create README
        readme_content = f"""# RAG Processing Exports
Generated on: {pd.Timestamp.now()}

## Directory Structure:
- `vector_databases/`: ChromaDB databases for semantic search
- `processed_data/`: JSON files with extracted and chunked content  
- `images/`: Extracted images from PDFs
- `metadata/`: Processing metadata and logs

## Quick Start:
1. Load vector database: `chromadb.PersistentClient(path="./vector_databases/[db_name]")`
2. Load processed data: `json.load(open("./processed_data/[file].json"))`
3. Access images: Check `./images/` directory

## Database Collections:
"""
        
        # Add collection info
        for db_path in self.current_files['vector_databases']:
            try:
                import chromadb
                client = chromadb.PersistentClient(path=str(db_path))
                collections = client.list_collections()
                readme_content += f"- {db_path.name}: {[c.name for c in collections]}\n"
            except:
                readme_content += f"- {db_path.name}: [access error]\n"
        
        # Write README
        with open(export_path / "README.md", 'w') as f:
            f.write(readme_content)
        
        # Copy files with organized structure
        copied_files = self.move_files(
            str(export_path), 
            copy_mode=True, 
            create_subdirs=True
        )
        
        # Create a simple loading script
        loader_script = '''
import chromadb
import json
from pathlib import Path

def load_vector_db(db_name="clinical_pdf_vectordb"):
    """Load ChromaDB database"""
    db_path = Path("vector_databases") / db_name
    if db_path.exists():
        client = chromadb.PersistentClient(path=str(db_path))
        collections = client.list_collections()
        return client, collections[0] if collections else None
    return None, None

def load_processed_data():
    """Load processed JSON data"""
    json_files = list(Path("processed_data").glob("*.json"))
    if json_files:
        with open(json_files[0]) as f:
            return json.load(f)
    return None

# Example usage:
# client, collection = load_vector_db()
# data = load_processed_data()
# results = collection.query(query_texts=["your search query"], n_results=5)
'''
        
        with open(export_path / "load_data.py", 'w') as f:
            f.write(loader_script)
        
        print(f"✅ RAG-ready export completed!")
        print(f"📁 Location: {export_path.absolute()}")
        print(f"📋 Files exported: {len(copied_files)}")
        print(f"💡 Use load_data.py for easy access to your processed data")
        
        return str(export_path.absolute())

# Initialize file manager
file_manager = FileManager()

# ==========================================
# QUICK ACCESS FUNCTIONS
# ==========================================

def show_files():
    """Quick function to show current file status"""
    file_manager._scan_files()  # Refresh
    file_manager.show_current_status()

def move_to_folder(destination_folder: str, copy_files: bool = False):
    """Quick function to move/copy files"""
    return file_manager.move_files(destination_folder, copy_mode=copy_files)

def access_database():
    """Quick function to access the vector database"""
    return file_manager.access_vector_db()

def debug_database():
    """Quick function to debug vector database issues"""
    return processor.debug_vector_db()

def fix_empty_database(pdf_path=None):
    """Quick function to fix empty database"""
    return processor.fix_empty_collection(pdf_path)

def verify_processing():
    """Verify the entire processing pipeline"""
    print("\n" + "🔍 PROCESSING PIPELINE VERIFICATION")
    print("="*50)
    
    # Check if PDF was processed
    if 'extracted_elements' in globals():
        print(f"✅ Extracted elements: {len(extracted_elements)}")
    else:
        print("❌ No extracted elements found")
    
    if 'chunked_elements' in globals():
        print(f"✅ Chunked elements: {len(chunked_elements)}")
    else:
        print("❌ No chunked elements found")
    
    # Check vector database
    debug_info = processor.debug_vector_db()
    
    # Provide fix suggestions
    if debug_info['document_count'] == 0:
        print("\n💡 SUGGESTED FIXES:")
        print("1. Run: fix_empty_database()")
        print("2. Or reprocess with: fix_empty_database('your_pdf_path.pdf')")
        print("3. Check if PDF path is correct in PDF_PATH variable")
    
    return debug_info



show_files()

# Move files (original files are deleted) --> This is not working in macOS , not sure why.. need to check in win system
#move_to_folder('/Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/Files/PDF_Processing')

# Copy files (original files remain)
move_to_folder('/Users/kunalgoswami/Documents/GitHub/MyCodes/RAG_PDF_GH_Share/Files/PDF_Processing', copy_files=True)



#Access Database

client, collection = access_database()

# Now you can search your processed data
if collection:
    results = collection.query(
        query_texts=["patient symptoms"],
        n_results=5
    )
    for doc in results['documents'][0]:
        print(doc[:200] + "...")
else:
    # Complete diagnostic and fix sequence
    print("🔍 Running complete diagnostic...")

    # Check what we have
    verify_processing()

    # Fix if needed  
    if processor.collection.count() == 0:
        print("\n🔧 Fixing empty collection...")
        success = fix_empty_database()
    
        if success:
            print("✅ Collection fixed! Testing search...")
            results = processor.search_similar_content("patient medical data", n_results=3)
        
            if results.get('documents', [[]])[0]:
                print(f"🎉 Success! Found {len(results['documents'][0])} results")
            else:
                print("⚠️ Collection populated but search not working")
        else:
            print("❌ Fix failed. Check PDF path and try manual reprocessing.")
    



# ==========================================
# USAGE EXAMPLES
# ==========================================

print("\n" + "="*70)
print("📁 FILE MANAGEMENT READY")
print("="*70)
print("Available functions:")
print("• show_files()                    - Show current files")
print("• move_to_folder('path')          - Move files to folder")  
print("• backup_to_drive('folder')       - Backup to Google Drive")
print("• prepare_rag_export('folder')    - Create RAG-ready export")
print("• access_database()               - Access vector database")
print("• debug_database()                - Debug vector database issues")
print("• fix_empty_database()            - Fix empty database")
print("• verify_processing()             - Verify entire pipeline")
print("\nExample usage:")
print("  show_files()")
print("  debug_database()                # If collection is empty")
print("  fix_empty_database()            # Fix empty collection")
print("  move_to_folder('/Users/yourname/Desktop/PDF_Processing')")
print("  prepare_rag_export('./my_project/rag_data')")
