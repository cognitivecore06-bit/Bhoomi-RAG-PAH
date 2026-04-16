"""
Chroma Database Handler Module
Stores and searches embedded chunks in Chroma DB
"""

from typing import List, Dict
import chromadb
from pathlib import Path


class ChromaDBHandler:
    """
    Manages Chroma vector database for RAG system
    """
    
    def __init__(self, db_path: str = None, collection_name: str = "rice_crops"):
        """
        Initialize Chroma DB
        
        Args:
            db_path: Path to store Chroma data (default: ./chroma_data)
            collection_name: Name of collection (for multiple crops)
        """
        if db_path is None:
            db_path = str(Path(__file__).parent.parent / "chroma_data")
        
        self.db_path = db_path
        self.collection_name = collection_name
        
        print(f"📦 Initializing Chroma DB at: {db_path}")
        
        # Create persistent client
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        print(f"✅ Connected to collection: {collection_name}")
        print(f"   Current docs in collection: {self.collection.count()}")
    
    
    def add_chunks_to_db(self, chunks: List[Dict]) -> bool:
        """
        Add embedded chunks to Chroma DB
        
        Args:
            chunks: List of chunks with embeddings
                   [{"chunk_id": 0, "text": "...", "embedding": [...], ...}, ...]
            
        Returns:
            True if successful
        """
        print(f"\n📥 Storing {len(chunks)} chunks in Chroma DB...")
        
        try:
            # Prepare data for Chroma
            ids = []
            metadatas = []
            documents = []
            embeddings = []
            
            for chunk in chunks:
                # Create globally unique ID by combining source + chunk_id
                unique_id = f"{chunk['source']}_{chunk['chunk_id']}"
                ids.append(unique_id)
                documents.append(chunk['text'])
                embeddings.append(chunk['embedding'])
                
                # Metadata for filtering later
                metadatas.append({
                    "source": chunk['source'],
                    "chunk_id": str(chunk['chunk_id']),
                    "char_count": str(chunk.get('char_count', 0))
                })
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            print(f"✅ Successfully stored {len(chunks)} chunks!")
            print(f"   Total docs in collection: {self.collection.count()}")
            return True
        
        except Exception as e:
            print(f"❌ Error storing chunks: {e}")
            return False
    
    
    def search_similar(self, query_text: str, query_embedding: List[float], 
                      top_k: int = 3) -> List[Dict]:
        """
        Search for similar chunks
        
        Args:
            query_text: The question/query text (for display)
            query_embedding: Embedding of the query
            top_k: Number of results to return (default: 3-5)
            
        Returns:
            List of similar chunks with scores
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and len(results['documents']) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    # Convert distance to similarity (closer = higher score)
                    similarity = 1 - results['distances'][0][i]  # Cosine similarity
                    
                    formatted_results.append({
                        "rank": i + 1,
                        "text": doc,
                        "source": results['metadatas'][0][i]['source'],
                        "similarity_score": round(similarity, 4),
                        "distance": round(results['distances'][0][i], 4)
                    })
            
            return formatted_results
        
        except Exception as e:
            print(f"❌ Error searching: {e}")
            return []
    
    
    def get_collection_info(self) -> Dict:
        """
        Get information about the collection
        
        Returns:
            Collection statistics
        """
        info = {
            "collection_name": self.collection_name,
            "total_documents": self.collection.count(),
            "db_path": self.db_path
        }
        return info
    
    
    def print_collection_stats(self):
        """
        Print collection statistics
        """
        info = self.get_collection_info()
        print(f"\n📊 Chroma DB Statistics:")
        print(f"   Collection: {info['collection_name']}")
        print(f"   Total chunks: {info['total_documents']}")
        print(f"   Storage path: {info['db_path']}")
    
    
    def clear_collection(self):
        """
        Delete all documents from collection (be careful!)
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Cleared collection: {self.collection_name}")
        except Exception as e:
            print(f"❌ Error clearing collection: {e}")


# Example usage
if __name__ == "__main__":
    from .embeddings import EmbeddingGenerator
    from .chunking_handler import TextChunker
    from .pdf_processor import PDFProcessor
    
    print("=" * 70)
    print("COMPLETE RAG PIPELINE TEST")
    print("=" * 70)
    
    # Step 1: Extract
    print("\n[1/4] EXTRACTING PDFs...")
    processor = PDFProcessor(r"D:\Pune_Agri_Hackathon\RAG\DATA\RICE\Crop_life_cycle_data")
    extracted_docs = processor.process_all_pdfs()
    
    # Step 2: Chunk
    print("\n[2/4] CHUNKING TEXT...")
    chunker = TextChunker(chunk_size=800, overlap=100)
    chunks = chunker.chunk_multiple_documents(extracted_docs)
    
    # Step 3: Embed
    print("\n[3/4] CREATING EMBEDDINGS...")
    embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    embedded_chunks = embedder.embed_chunks(chunks)
    
    # Step 4: Store in Chroma
    print("\n[4/4] STORING IN CHROMA DB...")
    chroma_handler = ChromaDBHandler(collection_name="rice_crops")
    chroma_handler.add_chunks_to_db(embedded_chunks)
    chroma_handler.print_collection_stats()
    
    # Test search
    print("\n" + "=" * 70)
    print("TESTING SEARCH FUNCTIONALITY")
    print("=" * 70)
    
    test_query = "How much water does rice need?"
    print(f"\n🔍 Test query: '{test_query}'")
    
    # Create embedding for query
    query_embedding = embedder.create_embedding(test_query)
    
    # Search
    results = chroma_handler.search_similar(test_query, query_embedding, top_k=3)
    
    print(f"\n📋 Top {len(results)} similar documents:")
    for result in results:
        print(f"\n   [{result['rank']}] Similarity: {result['similarity_score']} 📊")
        print(f"       Source: {result['source']}")
        print(f"       Text: {result['text'][:150]}...")