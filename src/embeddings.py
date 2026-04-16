"""
Embeddings Module
Convert text chunks to vector embeddings using Sentence-Transformers
"""

from typing import List, Dict
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingGenerator:
    """
    Generate embeddings for text chunks using Sentence-Transformers
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        
        Args:
            model_name: HuggingFace model name
                       - "all-MiniLM-L6-v2" (fast, 384 dimensions, recommended)
                       - "all-mpnet-base-v2" (accurate, 768 dimensions, slower)
        """
        print(f"🔄 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print(f"✅ Model loaded! Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    
    def create_embedding(self, text: str) -> List[float]:
        """
        Create embedding for single text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding as list of floats
        """
        embedding = self.model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    
    def create_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for multiple texts efficiently
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings
        """
        embeddings = self.model.encode(texts, convert_to_tensor=False)
        return embeddings.tolist()
    
    
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Add embeddings to chunks
        
        Args:
            chunks: List of chunks from TextChunker
                   [{"text": "...", "source": "...", ...}, ...]
            
        Returns:
            Same chunks with "embedding" field added
        """
        print(f"\n🔮 Creating embeddings for {len(chunks)} chunks...")
        
        # Extract texts
        texts = [chunk['text'] for chunk in chunks]
        
        # Create embeddings (batch processing is faster)
        embeddings = self.create_embeddings_batch(texts)
        
        # Add embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk['embedding'] = embeddings[i]
            
            # Progress every 500 chunks
            if (i + 1) % 500 == 0:
                print(f"   ✅ {i + 1}/{len(chunks)} chunks embedded")
        
        print(f"✅ All {len(chunks)} chunks embedded!")
        return chunks
    
    
    def get_embedding_stats(self, chunks: List[Dict]):
        """
        Print statistics about embeddings
        """
        if not chunks or 'embedding' not in chunks[0]:
            print("❌ No embeddings found in chunks")
            return
        
        embeddings = [c['embedding'] for c in chunks]
        embeddings_array = np.array(embeddings)
        
        print(f"\n📊 Embedding Statistics:")
        print(f"   Total embeddings: {len(embeddings)}")
        print(f"   Dimension: {embeddings_array.shape[1]}")
        print(f"   Mean value: {embeddings_array.mean():.4f}")
        print(f"   Std deviation: {embeddings_array.std():.4f}")
        print(f"   Min value: {embeddings_array.min():.4f}")
        print(f"   Max value: {embeddings_array.max():.4f}")


# Example usage
if __name__ == "__main__":
    from .chunking_handler import TextChunker
    from .pdf_processor import PDFProcessor
    
    # Step 1: Extract PDFs
    print("=" * 60)
    print("STEP 1: EXTRACTING PDFs")
    print("=" * 60)
    processor = PDFProcessor(r"D:\Pune_Agri_Hackathon\RAG\DATA\RICE\Crop_life_cycle_data")
    extracted_docs = processor.process_all_pdfs()
    
    # Step 2: Chunk documents
    print("\n" + "=" * 60)
    print("STEP 2: CHUNKING TEXT")
    print("=" * 60)
    chunker = TextChunker(chunk_size=800, overlap=100)
    chunks = chunker.chunk_multiple_documents(extracted_docs)
    chunker.print_chunk_stats(chunks)
    
    # Step 3: Create embeddings
    print("\n" + "=" * 60)
    print("STEP 3: CREATING EMBEDDINGS")
    print("=" * 60)
    embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    embedded_chunks = embedder.embed_chunks(chunks)
    embedder.get_embedding_stats(embedded_chunks)
    
    # Show sample
    if embedded_chunks:
        print(f"\n📄 Sample embedded chunk:")
        print(f"   Source: {embedded_chunks[0]['source']}")
        print(f"   Text: {embedded_chunks[0]['text'][:100]}...")
        print(f"   Embedding (first 5 values): {embedded_chunks[0]['embedding'][:5]}")