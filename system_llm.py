"""Policy-grounded answer providers with deterministic, topic-aware evidence extraction."""
from __future__ import annotations
import re
from typing import List, Dict, Any
from config import LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TEMPERATURE, OLLAMA_TIMEOUT, OLLAMA_RETRIES
from utils import build_strict_prompt

_NOT_AVAILABLE="Not available in policy"
_STOP=set("a an and are as at be can could do does for from get give how i in is it me my of on or our please the their them there these they this to us was we what when where which who why with would you your per".split())
_ALIASES={"criteria":"criterion","reviews":"review","days":"day","entitled":"entitlement","employees":"employee","carried":"carry"}

def _terms(value: str)->set[str]:
    out=set()
    for word in re.findall(r"[a-z0-9]+",value.lower()):
        if len(word)<=1 or word in _STOP: continue
        token=_ALIASES.get(word,word)
        if token.endswith("ies") and len(token)>4: token=token[:-3]+"y"
        elif token.endswith("s") and len(token)>3 and not token.endswith("ss"): token=token[:-1]
        out.add(token)
    return out

_TOPICS={
 "annual_leave":("annual leave","vacation leave"),"sick_leave":("sick leave",),"casual_leave":("casual leave",),
 "maternity_leave":("maternity leave",),"paternity_leave":("paternity leave",),
 "performance_review":("performance review","appraisal"),"remote_work":("remote work","work from home","wfh"),
 "health_insurance":("health insurance",),"provident_fund":("provident fund","epf"),"gratuity":("gratuity",)
}
def _topic(value: str)->str|None:
    text=" "+re.sub(r"[^a-z0-9]+"," ",value.lower())+" "
    for key,phrases in _TOPICS.items():
        if any(p in text for p in phrases): return key
    return None

def _topic_match(sentence: str,topic: str|None)->bool:
    if topic is None:return True
    text=" "+re.sub(r"[^a-z0-9]+"," ",sentence.lower())+" "
    phrases={
      "annual_leave":("annual leave","vacation leave"),"sick_leave":("sick leave",),"casual_leave":("casual leave",),
      "maternity_leave":("maternity leave",),"paternity_leave":("paternity leave",),
      "performance_review":("performance review","appraisal","performance improvement plan"),
      "remote_work":("remote work","work from home","wfh"),"health_insurance":("health insurance",),
      "provident_fund":("provident fund","epf"),"gratuity":("gratuity",)
    }
    return any(p in text for p in phrases.get(topic,(topic.replace("_"," "),)))

def _clean_sentence(sentence: str)->str:
    sentence=re.sub(r"^\[Source:[^\]]*\]\s*","",sentence,flags=re.I)
    sentence=re.sub(r"^.*?SECTION\s+\d+\s*:\s*[A-Z][A-Z ]{1,60}\s*=*","",sentence,flags=re.I)
    sentence=sentence.lstrip(" .|=")
    # Strip known subsection labels only; never consume the sentence body.
    sentence=re.sub(r"^\s*\d+(?:\.\d+)*\s+(?:Annual Leave|Sick Leave|Casual Leave|Maternity Leave|Paternity Leave|Annual Appraisals|Performance Improvement Plan(?:\s*\([^)]*\))?|Promotions|Professional Behaviour|Dress Code|Conflict of Interest|Confidentiality|Health Insurance|Provident Fund|Gratuity|Employee Assistance Programme|Work From Home(?: \(WFH\) Days)?|Eligibility|Equipment & Connectivity)\s*","",sentence,flags=re.I)
    sentence=re.sub(r"^\s*HRCompassAI[^.]*?\s+","",sentence,flags=re.I)
    return sentence.strip(" .")

def _post_process_answer(answer: str)->str:
    if not answer:return ""
    answer=answer.replace("\r\n","\n").replace("\r","\n")
    answer=re.sub(r"\n{3,}","\n\n",answer)
    answer=re.sub(r"[ \t]+"," ",answer)
    answer=re.sub(r" *\n *","\n",answer).strip()
    answer=re.sub(r"^(Answer:\s*)","",answer,flags=re.I)
    return re.sub(r"\.([A-Z])",r". \1",answer)

def answer_with_extracts(context: str,question: str)->str:
    """Select complete sentences only from the explicitly requested policy topic."""
    terms=_terms(question); topic=_topic(question)
    if not terms:return _NOT_AVAILABLE
    sentences=[]
    for part in re.split(r"(?<=[.!?])\s+|\n+",context):
        sentence=_clean_sentence(re.sub(r"\s+"," ",part).strip())
        if not sentence or re.search(r"sample hr policy document|^company:|^document:|={8,}",sentence,re.I): continue
        if _topic_match(sentence,topic): sentences.append(sentence)
    if not sentences:return _NOT_AVAILABLE
    topic_terms={
      "annual_leave":{"annual","leave"},"sick_leave":{"sick","leave"},"casual_leave":{"casual","leave"},
      "maternity_leave":{"maternity","leave"},"paternity_leave":{"paternity","leave"},
      "performance_review":{"performance","review","appraisal"},"remote_work":{"remote","work","home"},
      "health_insurance":{"health","insurance"},"provident_fund":{"provident","fund","epf"},"gratuity":{"gratuity"}
    }
    required=topic_terms.get(topic,set()); ranked=[]
    for pos,sentence in enumerate(sentences):
        words=_terms(sentence)
        if required and len(required & words)<min(2,len(required)):continue
        overlap=len(terms & words)
        if not overlap:continue
        score=overlap/max(1,len(terms))+(0.35 if required else 0.0)
        ranked.append((score,overlap,-pos,sentence))
    if not ranked:return _NOT_AVAILABLE
    ranked.sort(reverse=True); cutoff=max(0.45,ranked[0][0]*0.55)
    selected=[]; seen=set()
    for score,_overlap,_pos,sentence in ranked:
        if score<cutoff or sentence.lower() in seen:continue
        seen.add(sentence.lower()); selected.append(sentence)
        if len(selected)>=5:break
    return _post_process_answer(" ".join(selected)) if selected else _NOT_AVAILABLE

def _looks_like_document_dump(answer: str)->bool:
    return not answer or bool(re.search(r"sample hr policy document|={8,}|\bDOCUMENT:\s|\bCOMPANY:\s",answer,re.I)) or len(answer)>420

def _provider_answer_supported(answer: str,context: str,question: str)->bool:
    if not answer or answer.startswith("Error:") or _looks_like_document_dump(answer):return False
    if _topic(question):return False
    evidence=_terms(context)
    for sentence in re.split(r"(?<=[.!?])\s+",answer):
        words=_terms(sentence)
        if len(words)>=3 and len(words & evidence)/len(words)<0.65:return False
    return True

def answer_with_ollama(context: str,question: str)->str:
    import requests
    payload={"model":OLLAMA_MODEL,"prompt":build_strict_prompt(context,question),"stream":False,
             "options":{"temperature":OLLAMA_TEMPERATURE,"num_predict":400}}
    for attempt in range(OLLAMA_RETRIES):
        try:
            response=requests.post(f"{OLLAMA_BASE_URL}/api/generate",json=payload,timeout=OLLAMA_TIMEOUT)
            response.raise_for_status()
            return _post_process_answer(response.json().get("response",""))
        except requests.exceptions.RequestException as exc:
            if attempt==OLLAMA_RETRIES-1:return f"Error: LLM service unavailable ({exc.__class__.__name__})"
    return "Error: LLM request failed"

def answer_with_openai(context: str,question: str)->str:
    if not OPENAI_API_KEY:return "Error: OPENAI_API_KEY is not configured"
    try:
        from openai import OpenAI
        client=OpenAI(api_key=OPENAI_API_KEY)
        response=client.chat.completions.create(model=OPENAI_MODEL,messages=[{"role":"user","content":build_strict_prompt(context,question)}],
                                                temperature=OLLAMA_TEMPERATURE,max_tokens=500)
        return _post_process_answer(response.choices[0].message.content or "")
    except Exception as exc:return f"Error: LLM request failed ({exc.__class__.__name__})"

def generate_answer(question: str,results: List[Dict[str,Any]],context: str)->str:
    if not context:return _NOT_AVAILABLE
    evidence=answer_with_extracts(context,question)
    if LLM_PROVIDER=="extractive" or evidence==_NOT_AVAILABLE:return evidence
    if LLM_PROVIDER in {"openai","ollama"}:
        candidate=answer_with_openai(context,question) if LLM_PROVIDER=="openai" else answer_with_ollama(context,question)
        return candidate if _provider_answer_supported(candidate,context,question) else evidence
    return f"Error: Unsupported LLM_PROVIDER '{LLM_PROVIDER}'"
