import networkx as nx
import difflib
import re
from extractor import extract_entities_and_relations
from config import get_llm_response

class GraphRAG:
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity_chunks = {}
        self.chunks_by_id = {}
        
    def build_graph(self, chunks):
        print("Extracting entities and relations...")
        from tqdm import tqdm
        import time
        total_tokens = 0
        all_triples = []
        
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        
        for ch in tqdm(chunks, desc="Building Graph"):
            triples, tokens = extract_entities_and_relations(ch["text"], ch["chunk_id"], ch["doc_id"])
            total_tokens += tokens
            all_triples.extend(triples)
            
        print("Deduplicating entities...")
        def normalize(name):
            n = re.sub(r"\s+", " ", str(name)).strip()
            return n.strip(' .,:;"\'')
            
        raw_names = sorted({normalize(t[k]) for t in all_triples for k in ("subject", "object")} - {""})
        canonical, canon_list = {}, []
        for e in raw_names:
            match = difflib.get_close_matches(e.lower(), [c.lower() for c in canon_list], n=1, cutoff=0.92)
            if match:
                canonical[e] = next(c for c in canon_list if c.lower() == match[0])
            else:
                canon_list.append(e)
                canonical[e] = e
                
        def canon(name):
            return canonical.get(normalize(name), normalize(name))

        entity_type = {}
        for t in all_triples:
            s, o = canon(t["subject"]), canon(t["object"])
            if not s or not o: continue
            
            if t["subject_type"]: entity_type.setdefault(s, t["subject_type"])
            if t["object_type"]: entity_type.setdefault(o, t["object_type"])
            
            self.graph.add_node(s, type=entity_type.get(s, ""))
            self.graph.add_node(o, type=entity_type.get(o, ""))
            self.graph.add_edge(s, o, relation=t["relation"], chunk_id=t["chunk_id"], doc_id=t["doc_id"])
            
            self.entity_chunks.setdefault(s, set()).add(t["chunk_id"])
            self.entity_chunks.setdefault(o, set()).add(t["chunk_id"])

        print(f"Graph construction completed! Total nodes: {self.graph.number_of_nodes()}, edges: {self.graph.number_of_edges()}. Tokens: {total_tokens}")

    def visualize(self, output_path="graph.png"):
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 12))
            pos = nx.spring_layout(self.graph)
            nx.draw(self.graph, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=2000, font_size=10)
            
            edge_labels = {(u, v): d.get("relation", "") for u, v, d in self.graph.edges(data=True)}
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=8)
            plt.savefig(output_path)
            plt.close()
            print(f"Graph visualization saved to {output_path}")
        except ImportError:
            print("matplotlib is not installed. Skipping visualization.")

    def link_entities(self, query, max_seeds=5):
        ql = query.lower()
        seeds = [n for n in self.graph.nodes if n.lower() in ql]
        if not seeds:
            names = list(self.graph.nodes)
            for token in re.findall(r"[A-Za-z][A-Za-z0-9&.\- ]{2,}", query):
                m = difflib.get_close_matches(token.strip().lower(),
                                              [x.lower() for x in names], n=1, cutoff=0.8)
                if m:
                    seeds += [x for x in names if x.lower() == m[0] and x not in seeds]
        return sorted(set(seeds), key=lambda n: self.graph.degree(n), reverse=True)[:max_seeds]

    def k_hop_subgraph(self, seeds, hops=2, max_nodes=40):
        nodes, frontier = set(seeds), set(seeds)
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                nxt.update(self.graph.successors(n)); nxt.update(self.graph.predecessors(n))
            nodes.update(nxt); frontier = nxt
            if len(nodes) >= max_nodes:
                break
        return self.graph.subgraph(list(nodes)[:max_nodes])

    def verbalize(self, sg):
        lines = {f"({u}) -[{d.get('relation','related_to')}]-> ({v})"
                 for u, v, d in sg.edges(data=True)}
        return "\n".join(sorted(lines))

    def gather_chunks(self, sg, limit=6):
        cids, texts = [], []
        for n in sg.nodes:
            for cid in self.entity_chunks.get(n, []):
                if cid not in cids:
                    cids.append(cid)
        for cid in cids[:limit]:
            if cid in self.chunks_by_id:
                texts.append(f"[{cid}] " + self.chunks_by_id[cid]["text"][:600])
        return texts

    def query(self, question: str) -> str:
        seeds = self.link_entities(question)
        sg = self.k_hop_subgraph(seeds, hops=2)
        facts = self.verbalize(sg)
        evidence = "\n\n".join(self.gather_chunks(sg))
        prompt = (
            "Answer the question using the KNOWLEDGE-GRAPH FACTS and SUPPORTING TEXT below. "
            "Reason across multiple connected facts (multi-hop) when needed. "
            "If the context is insufficient, say so.\n\n"
            "QUESTION: " + question + "\n\n"
            "KNOWLEDGE-GRAPH FACTS:\n" + (facts or "(none found)") + "\n\n"
            "SUPPORTING TEXT:\n" + (evidence or "(none)") + "\n\n"
            "ANSWER:"
        )
        ans, _ = get_llm_response(prompt)
        return ans
