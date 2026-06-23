import os
import time
from graph import GraphRAG
from flat_rag import FlatRAG

def load_data(folder_path="dataset", limit=None):
    print("\n=== PART 2: Load & Chunk the Corpus ===")
    chunks = []
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} does not exist.")
        return chunks
        
    files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
    
    if limit:
        files = files[:limit]
        
    for file in files:
        with open(os.path.join(folder_path, file), 'r', encoding='utf-8') as f:
            content = f.read().strip()
            # chunking
            chunk_size = 1200
            overlap = 150
            start = 0
            j = 0
            while start < len(content):
                end = start + chunk_size
                ctext = content[start:end]
                chunks.append({
                    "chunk_id": f"{file}::ch{j}",
                    "doc_id": file,
                    "text": ctext
                })
                if end >= len(content): break
                start = max(0, end - overlap)
                j += 1
    
    print(f"Loaded {len(files)} docs -> {len(chunks)} chunks.")
    return chunks

def main():
    print("=== PART 1: Concepts ===")
    print("Initializing pipeline comparison between Flat RAG and Graph RAG...")
    
    # Giới hạn 1 document (~130 chunks) để xử lý vừa phải, mất khoảng ~2 phút.
    texts = load_data(limit=1)
    if not texts:
        return
    
    print("\n=== PART 5: Vector Index (for Flat RAG) ===")
    flat_rag = FlatRAG()
    flat_rag.index(texts)
    
    print("\n=== PART 3 & 4: Entity Extraction & Graph Construction (with Deduplication) ===")
    start_time = time.time()
    graph_rag = GraphRAG()
    graph_rag.build_graph(texts)
    build_time = time.time() - start_time
    print(f"Graph built in {build_time:.2f} seconds.")
    
    print("\nVisualizing graph...")
    graph_rag.visualize()
    
    questions = [
        "How does the electric vehicle sector connect to charging infrastructure and government policy?",
        "Which companies are mentioned in relation to EV market growth, and how are they connected?",
        "What financial trends or sentiments are associated with renewable energy investments?",
        "How do government incentives relate to EV adoption across regions?"
    ]
    
    print("\n=== PART 6, 7 & 8: Flat RAG vs GraphRAG Comparison ===")
    for q in questions:
        print(f"\nQuestion: {q}")
        print("Flat RAG Answer (Part 7):")
        try:
            print(flat_rag.query(q))
        except Exception as e:
            print(f"Error with FlatRAG: {e}")
            
        print("-" * 40)
        print("GraphRAG Answer (Part 6):")
        try:
            print(graph_rag.query(q))
        except Exception as e:
            print(f"Error with GraphRAG: {e}")
        print("=" * 60)

if __name__ == "__main__":
    main()
