import json
import re
from config import get_llm_response

EXTRACT_SYSTEM = "You are an information-extraction engine that builds knowledge graphs from text."

def parse_json_triples(raw):
    if not raw: return []
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*", "", text).strip().strip("`").strip()
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m: return []
        try: data = json.loads(m.group(0))
        except Exception: return []
    return data.get("triples", []) if isinstance(data, dict) else []

def extract_entities_and_relations(text: str, chunk_id: str, doc_id: str):
    prompt = (
        f"{EXTRACT_SYSTEM}\n\n"
        "Extract the key ENTITIES and RELATIONSHIPS from the text below.\n"
        "Return ONLY valid JSON in this exact shape (no prose, no markdown):\n"
        '{"triples": [{"subject": "", "subject_type": "", "relation": "", "object": "", "object_type": ""}]}\n\n'
        "Guidelines:\n"
        "- subject/object must be specific named entities (company, sector, technology, product, place, person, metric).\n"
        "- relation is a short snake_case verb phrase: operates_in, invests_in, competes_with, located_in, produces, reported.\n"
        "- Use canonical, concise entity names. Skip vague pronouns.\n"
        "- Return at most 15 of the most important triples.\n\n"
        "Text:\n<<<\n" + text[:3500] + "\n>>>"
    )
    
    try:
        raw_response, tokens = get_llm_response(prompt)
        triples = parse_json_triples(raw_response)
        
        all_triples = []
        for t in triples:
            if not (t.get("subject") and t.get("object") and t.get("relation")):
                continue
            all_triples.append({
                "chunk_id": chunk_id, "doc_id": doc_id,
                "subject": str(t["subject"]).strip(),
                "subject_type": str(t.get("subject_type", "")).strip(),
                "relation": str(t["relation"]).strip(),
                "object": str(t["object"]).strip(),
                "object_type": str(t.get("object_type", "")).strip(),
            })
        return all_triples, tokens
    except Exception as e:
        print(f"Error extracting from text: {e}")
        return [], 0
