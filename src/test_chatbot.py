"""
Simple Test Interface for RAG Chatbot
No fancy design, just test functionality
"""

from .pdf_processor import PDFProcessor
from .chunking_handler import TextChunker
from .embeddings import EmbeddingGenerator
from .chroma_handler import ChromaDBHandler
from .groq_handler import GroqHandler


class SimpleChatbot:
    """
    Simple RAG Chatbot for testing
    """
    
    def __init__(self):
        """
        Initialize all components
        """
        print("\n" + "="*70)
        print("🌾 INITIALIZING RAG CHATBOT")
        print("="*70)
        
        # Load Chroma DB
        print("\n📦 Loading Chroma DB...")
        self.chroma = ChromaDBHandler(collection_name="rice_crops")
        print(f"   ✅ Loaded {self.chroma.collection.count()} chunks")
        
        # Load Embedding Model
        print("\n🔮 Loading Embedding Model...")
        self.embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        
        # Load Groq
        print("\n🧠 Loading Groq LLM...")
        self.groq = GroqHandler()
        
        print("\n✅ READY!\n")
    
    
    def chat(self, question: str):
        """
        Ask question and get answer
        """
        print("\n" + "-"*70)
        print(f"❓ QUESTION: {question}\n")
        
        # 1. Create embedding
        print("🔍 Step 1: Finding relevant documents...")
        query_embedding = self.embedder.create_embedding(question)
        
        # 2. Search Chroma
        results = self.chroma.search_similar(question, query_embedding, top_k=3)
        
        if not results:
            print("   ❌ No relevant documents found!")
            return
        
        print(f"   ✅ Found {len(results)} relevant documents:")
        for r in results:
            print(f"      - {r['source']} (Similarity: {r['similarity_score']})")
        
        # 3. Generate answer
        print("\n💭 Step 2: Generating answer from LLM...")
        answer = self.groq.generate_answer(question, results)
        
        # 4. Display
        print(f"\n✅ ANSWER:\n{answer}\n")
        print("-"*70)


# Main execution
if __name__ == "__main__":
    try:
        chatbot = SimpleChatbot()
        
        print("\n" + "="*70)
        print("💬 INTERACTIVE RAG CHATBOT")
        print("="*70)
        print("\nType your questions below")
        print("Type 'quit' or 'exit' to stop\n")
        
        while True:
            question = input("❓ Ask a question: ").strip()
            
            if question.lower() in ['quit', 'exit']:
                print("\n👋 Thank you for using Rice RAG Chatbot!")
                break
            
            if not question:
                print("⚠️ Please enter a valid question\n")
                continue
            
            chatbot.chat(question)
    
    except Exception as e:
        print(f"❌ Error: {e}")