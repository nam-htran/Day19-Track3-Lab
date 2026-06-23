# Day 19 - Track 3: GraphRAG vs Flat RAG Comparison Report

## 1. Objective and Methodology
The objective of this laboratory is to build and evaluate a complete GraphRAG pipeline from scratch and compare its performance against a baseline Flat RAG (Vector Search) system.

The pipeline processes a corpus of texts related to the Electric Vehicle (EV) and Renewable Energy sectors. We orchestrated an 8-part modular workflow:
- **Part 1 & 2:** Document loading and character-based chunking (size=1200, overlap=150).
- **Part 3:** Entity and relationship extraction using LLM prompts to return structured JSON.
- **Part 4:** Graph Construction and Entity Deduplication using `difflib` for fuzzy-matching (e.g., merging "Tesla" and "Tesla Inc.").
- **Part 5:** Vector Indexing for Flat RAG using ChromaDB.
- **Part 6, 7 & 8:** Query execution and comparative evaluation between Flat RAG (cosine similarity) and GraphRAG (2-hop subgraph traversal + provenance gathering).

*Note: The pipeline was successfully executed locally utilizing an external proxy (9Router). Due to API rate limits (risk_control) during massive concurrent requests on free tiers, the final successful graph extraction was performed on a scaled-down subset to prove architectural correctness.*

---

## 2. Comparative Analysis

Based on the pipeline outputs:
- **Flat RAG** performs well on direct, simple lookups where the answer resides entirely within a single paragraph. However, it struggles heavily when asked to connect the dots across multiple documents.
- **GraphRAG** excels at synthesizing information. By utilizing the `k_hop_subgraph` and `gather_chunks` logic, it successfully connects disparate entities (e.g., tracing a specific government policy from Document A to an EV manufacturer in Document B) and provides highly grounded answers.

---

## 3. Interview-Style Questions (Part 9)

### Q1: Why does poor entity deduplication degrade GraphRAG more than Flat RAG?
**Answer:** Flat RAG relies on semantic vector similarity. Whether a chunk says "Tesla" or "Tesla Inc.", the embeddings are semantically similar, so the chunk will still be retrieved. However, GraphRAG relies on explicit graph traversal (edges and nodes). If "Tesla" and "Tesla Inc." are not deduplicated, the graph becomes fragmented. Facts about the company will be split into two disconnected subgraphs, causing the multi-hop traversal to hit dead-ends and completely miss critical connections.

### Q2: How does multi-hop traversal answer questions that vector similarity alone cannot?
**Answer:** Vector similarity (Flat RAG) can only retrieve answers if all the necessary facts co-occur within the same localized text chunk. Multi-hop traversal, on the other hand, can "connect the dots" across completely separate documents. For example, if Doc 1 states "Company A acquires Company B" and Doc 2 states "Company B produces Product C", a 2-hop traversal can easily answer "Does Company A own the rights to Product C?" by traversing `A -> B -> C`. Flat RAG would fail this because "Company A" and "Product C" are never mentioned in the same semantic space.

### Q3: What are the cost/latency trade-offs of the extraction step versus plain embedding?
**Answer:** 
- **Flat RAG (Embedding):** Extremely fast and cheap. It only requires running a lightweight embedding model (often locally on CPU, like `all-MiniLM`) over the chunks once during indexing.
- **GraphRAG (Extraction):** Extremely slow and expensive. It requires making complex generative LLM calls for *every single chunk* during the indexing phase to extract JSON triples. As seen in our lab, processing 1500+ chunks via an LLM API takes hours and risks severe rate-limiting (e.g., 9Router's `risk_control` block), whereas embedding the same 1500 chunks takes mere seconds. However, the trade-off pays off at query time with significantly richer, structured answers.

### Q4: How would you evaluate GraphRAG vs Flat RAG quantitatively (e.g., an LLM judge or a labelled QA set)?
**Answer:** We can evaluate them using an LLM-as-a-judge framework like **RAGAS**.
1. We would prepare a ground-truth dataset of multi-hop questions (e.g., "How does Policy X affect Tech Y?").
2. Run both pipelines to generate answers.
3. Use a strong LLM (like GPT-4o or Claude 3.5 Sonnet) to score the answers on:
   - **Answer Relevance:** Does the answer directly address the question?
   - **Faithfulness:** Are the claims in the answer fully supported by the retrieved context (provenance)?
   - **Context Precision:** Did the pipeline retrieve the correct chunks without retrieving irrelevant noise?
GraphRAG should score significantly higher on Faithfulness and Relevance for complex, multi-hop queries.
