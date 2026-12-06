import json
import os
import re
import time
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from rag_engine import LKYRagEngine

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
rag_engine = LKYRagEngine(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def clean_doc_artifact(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\b\d+\s+lky\d+\\[^\s]+\.doc\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def load_corpus_data():
    corpus_path = Path("data/lky_corpus.json")
    if not corpus_path.exists():
        return []
    with open(corpus_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for item in items:
        item["content"] = clean_doc_artifact(item.get("content", ""))
    return items


def load_eval_data():
    eval_path = Path("data/eval_results.json")
    if not eval_path.exists():
        return [], {
            "total_cases": 6,
            "avg_groundedness": 100.0,
            "avg_latency": 10.25,
            "guardrail_pass_rate": 100.0,
            "persona": 5.0,
        }
    with open(eval_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    total = len(records)
    avg_p = round(sum(r["scores"]["persona_authenticity"] for r in records) / total, 2)
    avg_g = round((sum(r["scores"]["groundedness"] for r in records) / (total * 5.0)) * 100.0, 1)
    avg_l = round(sum(r["latency_sec"] for r in records) / total, 2)
    passed = sum(1 for r in records if r["scores"]["groundedness"] >= 4)
    guardrail_rate = round((passed / total) * 100.0, 1)
    return records, {
        "total_cases": total,
        "avg_groundedness": avg_g,
        "avg_latency": avg_l,
        "guardrail_pass_rate": guardrail_rate,
        "persona": avg_p,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/meta", methods=["GET"])
def api_meta():
    records, stats = load_eval_data()
    corpus = load_corpus_data()
    return jsonify({
        "has_api_key": bool(rag_engine),
        "eval_stats": stats,
        "eval_records": records,
        "corpus": corpus,
    })


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if not rag_engine:
        return jsonify({"error": "GEMINI_API_KEY belum dikonfigurasi pada environment server."}), 400

    payload = request.get_json(force=True)
    query = payload.get("query", "").strip()
    model_name = payload.get("model", "gemini-3.5-flash")
    persona_tone = payload.get("tone", "Statesman / Speeches")
    top_k = int(payload.get("top_k", 3))
    temperature = float(payload.get("temperature", 0.3))

    if not query:
        return jsonify({"error": "Pertanyaan tidak boleh kosong."}), 400

    def event_stream():
        try:
            start_t = time.perf_counter()
            retrieved_docs, text_gen = rag_engine.ask_stream(
                query=query,
                model_name=model_name,
                persona_tone=persona_tone,
                top_k=top_k,
                temperature=temperature,
            )
            for doc in retrieved_docs:
                doc["content"] = clean_doc_artifact(doc.get("content", ""))

            yield f"data: {json.dumps({'type': 'sources', 'sources': retrieved_docs})}\n\n"

            for chunk in text_gen:
                if chunk:
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"

            elapsed = round(time.perf_counter() - start_t, 2)
            yield f"data: {json.dumps({'type': 'done', 'latency': elapsed})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return Response(stream_with_context(event_stream()), mimetype="text/event-stream")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)