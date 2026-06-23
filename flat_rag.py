import chromadb
from config import get_llm_response

class FlatRAG:
    def __init__(self, collection_name="tech_corpus"):
        self.chroma_client = chromadb.Client()
        try:
            self.chroma_client.delete_collection(name=collection_name)
        except Exception:
            pass
        self.collection = self.chroma_client.create_collection(name=collection_name)
        
    def index(self, chunks):
        ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [{"doc_id": c["doc_id"]} for c in chunks]
        
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Indexed {len(chunks)} chunks into Flat RAG.")
        
    def query(self, question: str) -> str:
        results = self.collection.query(
            query_texts=[question],
            n_results=4
        )
        
        if not results["documents"] or not results["documents"][0]:
            context = "No context retrieved."
        else:
            context = "\n\n".join(f"[{results['ids'][0][i]}] " + doc[:700] 
                                for i, doc in enumerate(results["documents"][0]))
        
        prompt = (
            "Answer the question using ONLY the context passages below. "
            "If the answer is not in the context, say you don't have enough information.\n\n"
            f"QUESTION: {question}\n\n"
            f"CONTEXT:\n{context}\n\n"
            "ANSWER:"
        )
        ans, _ = get_llm_response(prompt)
        return ans
