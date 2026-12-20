"""Read-only hybrid retrieval: FAISS candidate union plus a full lexical metadata scan."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Tuple
import json, re
import faiss
import numpy as np
from config import EMBEDDING_DIMENSION, EMBEDDING_MARKER_PATH, EMBEDDING_MODEL_NAME, EMBEDDING_PROVIDER
from embeddings import encode_query, embed_chunks

TOP_K = 3
SIMILARITY_THRESHOLD = 0.20
_STOP = set("a an and are as at be can could do does for from get give how i in is it me my of on or our please the their them there these they this to us was we what when where which who why with would you your per".split())
_ALIASES = {"days":"day","entitled":"entitlement","entitlements":"entitlement","employees":"employee","carried":"carry","criteria":"criterion","reviews":"review","vacation":"annual"}

def _tokens(value: str) -> set[str]:
    out=set()
    for word in re.findall(r"[a-z0-9]+", value.lower()):
        if len(word)>1 and word not in _STOP:
            token=_ALIASES.get(word,word)
            if token.endswith("ies") and len(token)>4: token=token[:-3]+"y"
            elif token.endswith("s") and len(token)>3 and not token.endswith("ss"): token=token[:-1]
            out.add(token)
    return out

_TOPICS = {
 "annual_leave":("annual leave","vacation leave"), "sick_leave":("sick leave",),
 "casual_leave":("casual leave",), "maternity_leave":("maternity leave",),
 "paternity_leave":("paternity leave",), "performance_review":("performance review","appraisal"),
 "remote_work":("remote work","work from home","wfh"), "health_insurance":("health insurance",),
 "provident_fund":("provident fund","epf"), "gratuity":("gratuity",)
}
def _topic(value: str) -> str | None:
    text=" "+re.sub(r"[^a-z0-9]+"," ",value.lower())+" "
    for key, phrases in _TOPICS.items():
        if any(p in text for p in phrases): return key
    return None

def _has_topic(value: str, topic: str) -> bool:
    text=" "+re.sub(r"[^a-z0-9]+"," ",value.lower())+" "
    return any(p in text for p in _TOPICS.get(topic,(topic.replace("_"," "),)))

def _lexical_relevance(query: str, text: str) -> float:
    terms=_tokens(query)
    if not terms: return 0.0
    coverage=len(terms & _tokens(text))/len(terms)
    topic=_topic(query)
    return min(1.0, coverage+(0.35 if topic and _has_topic(text,topic) else 0.0))

def _embedding_signature() -> Dict[str, Any]:
    return {"provider":EMBEDDING_PROVIDER,"model":EMBEDDING_MODEL_NAME,"dimension":EMBEDDING_DIMENSION,"version":1}

def save_metadata(chunk_records: List[Dict[str, Any]], metadata_path: Path) -> None:
    metadata_path.parent.mkdir(parents=True,exist_ok=True)
    metadata_path.write_text(json.dumps(chunk_records,ensure_ascii=False,indent=2),encoding="utf-8")

def load_metadata(metadata_path: Path) -> List[Dict[str, Any]]:
    return json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []

def build_faiss_index(chunk_records: List[Dict[str, Any]]) -> faiss.Index:
    vectors=embed_chunks(chunk_records)
    if vectors.size==0: raise ValueError("No chunk embeddings available to build index.")
    if vectors.ndim!=2 or vectors.shape[1]!=EMBEDDING_DIMENSION: raise ValueError("Unexpected embedding dimension.")
    index=faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors); return index

def save_faiss_index(index: faiss.Index,index_path: Path)->None:
    index_path.parent.mkdir(parents=True,exist_ok=True); faiss.write_index(index,str(index_path))

def load_faiss_index(index_path: Path)->faiss.Index|None:
    if not index_path.exists() or not EMBEDDING_MARKER_PATH.exists(): return None
    try:
        signature=json.loads(EMBEDDING_MARKER_PATH.read_text(encoding="utf-8"))
        if signature!=_embedding_signature(): return None
        index=faiss.read_index(str(index_path))
        return index if index.d==EMBEDDING_DIMENSION else None
    except (OSError,ValueError,RuntimeError): return None

def upsert_index(chunk_records: List[Dict[str, Any]],index_path: Path,metadata_path: Path)->faiss.Index:
    index=build_faiss_index(chunk_records); save_faiss_index(index,index_path); save_metadata(chunk_records,metadata_path)
    EMBEDDING_MARKER_PATH.parent.mkdir(parents=True,exist_ok=True)
    EMBEDDING_MARKER_PATH.write_text(json.dumps(_embedding_signature(),sort_keys=True),encoding="utf-8")
    return index

def retrieve_chunks(query: str,index: faiss.Index,chunk_records: List[Dict[str, Any]],top_k: int=TOP_K,threshold: float=SIMILARITY_THRESHOLD)->List[Dict[str,Any]]:
    """Union vector candidates with lexical matches from every metadata record.

    This query-time operation never modifies the FAISS index or metadata files.
    """
    if not query.strip() or not chunk_records: return []
    vector_scores={}
    if index is not None and index.ntotal:
        try:
            q=encode_query(query); k=min(max(top_k*8,top_k),len(chunk_records),index.ntotal)
            scores,ids=index.search(q,k)
            vector_scores={int(i):float(s) for s,i in zip(scores[0],ids[0]) if 0<=int(i)<len(chunk_records)}
        except (ValueError,RuntimeError,AssertionError): pass
    topic=_topic(query); ranked=[]
    for idx,row in enumerate(chunk_records):
        body=str(row.get("text","")); lexical=_lexical_relevance(query,body); sim=vector_scores.get(idx,0.0)
        if topic and topic.endswith("_leave") and not _has_topic(body,topic): continue
        if sim<threshold and lexical<0.20: continue
        if lexical<0.20 and sim<threshold: continue
        score=0.25*max(0.0,min(1.0,sim))+0.75*lexical
        ranked.append((score,lexical,sim,idx,row))
    ranked.sort(key=lambda item:(item[0],item[1],item[2]),reverse=True)
    results=[]; seen=set()
    for score,lexical,sim,idx,row in ranked:
        key=(str(row.get("source","")),int(row.get("page",1)),int(row.get("chunk_index",idx)))
        if key in seen: continue
        seen.add(key)
        results.append({"text":row["text"],"source":row["source"],"page":row["page"],"chunk_index":row.get("chunk_index",0),
          "similarity":sim,"lexical_relevance":round(lexical,4),"relevance":round(score,4),"confidence":round(max(0.0,min(1.0,score)),4)})
        if len(results)>=top_k: break
    return results

def confidence_label(similarity: float)->str:
    if similarity>=0.65:return "High"
    if similarity>=0.45:return "Medium"
    return "Low"
