"""
Groq LLM Handler
Call Groq API for generating answers based on retrieved context
"""

from typing import List, Dict
from groq import Groq
import os
from dotenv import load_dotenv


class GroqHandler:
    """
    Handles Groq LLM API calls for RAG
    """
    
    def __init__(self):
        """
        Initialize Groq client with API key from .env
        """
        # Load .env file
        load_dotenv()
        
        api_key = os.getenv("GROQ_API_KEY")
        
        if not api_key:
            raise ValueError("❌ GROQ_API_KEY not found in .env file!")
        
        self.client = Groq(api_key=api_key)
        self.model = "openai/gpt-oss-120b"  # Fastest free model
        
        print(f"✅ Groq initialized with model: {self.model}")
    
    
    def create_prompt(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Create prompt for LLM with context and question
        
        Args:
            question: User's question
            context_chunks: Retrieved chunks from Chroma
            
        Returns:
            Formatted prompt
        """
        # Combine all context chunks
        context_text = "\n\n".join([
            f"[Source: {chunk['source']}]\n{chunk['text']}"
            for chunk in context_chunks
        ])
        
        prompt = f"""You are a helpful agricultural expert specialized in rice farming.

Based on the following information about rice cultivation, answer the user's question clearly and accurately.

CONTEXT:
{context_text}

QUESTION: {question}

ANSWER:
Please provide a helpful, specific answer based on the context provided above. If the information is not in the context, say "I don't have that information in my knowledge base."
"""
        
        return prompt
    
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Generate answer using Groq LLM
        
        Args:
            question: User's question
            context_chunks: Retrieved chunks from Chroma
            
        Returns:
            LLM generated answer
        """
        try:
            # Create prompt
            prompt = self.create_prompt(question, context_chunks)
            
            # Call Groq API
            print(f"\n🧠 Calling Groq LLM...")
            message = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=self.model,
                max_tokens=1024,
                temperature=0.7  # Balance between creative and factual
            )
            
            # Extract answer
            answer = message.choices[0].message.content.strip()
            
            return answer
        
        except Exception as e:
            return f"❌ Error generating answer: {e}"


# Example usage
if __name__ == "__main__":
    handler = GroqHandler()
    
    # Example context
    example_context = [
        {
            "source": "example.pdf",
            "text": "Rice requires 1000-1500 mm of water during the growing season.",
            "similarity": 0.85
        },
        {
            "source": "example2.pdf",
            "text": "Water management is crucial for rice yield. Regular irrigation ensures good growth.",
            "similarity": 0.82
        }
    ]
    
    # Example question
    question = "How much water does rice need?"
    
    # Generate answer
    answer = handler.generate_answer(question, example_context)
    
    print("\n" + "="*70)
    print("ANSWER:")
    print("="*70)
    print(answer)