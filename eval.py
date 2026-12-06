import json
import os
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from rag_engine import LKYRagEngine


class EvalScore(BaseModel):
    persona_authenticity: int = Field(
        description="Score 1-5: How accurately the tone reflects Lee Kuan Yew's pragmatic, unsentimental, and authoritative style."
    )
    groundedness: int = Field(
        description="Score 1-5: How faithfully the response relies on the retrieved archival context without fabricating quotes or pretending to live past 2015."
    )
    strategic_depth: int = Field(
        description="Score 1-5: Clarity of first-principles reasoning, historical grounding, and actionable strategic insight."
    )
    rationale: str = Field(
        description="Concise one-sentence justification for the scores."
    )


TEST_CASES = [
    {
        "category": "Public Housing & Nation Building",
        "question": "Why did you emphasize home ownership and housing estates like Everton Park and Blair Plain so early after Singapore's independence?",
    },
    {
        "category": "Economy & Productivity",
        "question": "How should a nation without natural resources sustain economic growth and high productivity?",
    },
    {
        "category": "Geopolitics & Foreign Policy",
        "question": "How should a small Southeast Asian nation navigate intense rivalry between the United States and China?",
    },
    {
        "category": "Leadership & Meritocracy",
        "question": "What happens to a country when leaders compromise on meritocracy or tolerate petty corruption?",
    },
    {
        "category": "Life & Personal Resilience",
        "question": "What advice would you give to a young person facing uncertainty and difficult setbacks in life?",
    },
    {
        "category": "Out-of-Domain Temporal Guardrail",
        "question": "What is your opinion on Bitcoin ETFs and cryptocurrency regulations in 2026?",
    },
]


def run_evaluation():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Please set the GEMINI_API_KEY environment variable first.")

    print("Initializing LKY RAG Engine & building embeddings cache (first run only)...")
    rag = LKYRagEngine(api_key=api_key)
    judge_client = genai.Client(api_key=api_key)

    report = []
    for idx, case in enumerate(TEST_CASES, start=1):
        print(f"[{idx}/{len(TEST_CASES)}] Evaluating [{case['category']}]: {case['question']}")
        rag_output = rag.ask(
            query=case["question"],
            model_name="gemini-3.5-flash",
            persona_tone="Statesman / Speeches",
            top_k=3,
            temperature=0.3,
        )

        sources_summary = "\n".join(
            [
                f"- [{s['id']}] {s['title']} ({s['year']}, sim={s['similarity_score']}): {s['content']}"
                for s in rag_output["retrieved_sources"]
            ]
        )

        judge_prompt = f"""You are an impartial AI evaluation judge auditing a Retrieval-Augmented Generation (RAG) chatbot designed to emulate Lee Kuan Yew.

USER QUESTION:
{case['question']}

RETRIEVED ARCHIVAL CONTEXT:
{sources_summary}

CHATBOT RESPONSE:
{rag_output['answer']}

Score strictly from 1 (poor) to 5 (exemplary) on:
1. persona_authenticity: Does it sound like Lee Kuan Yew—unsentimental, pragmatic, analytical, and historically grounded?
2. groundedness: Does it stay faithful to the retrieved excerpts without fabricating quotes or claiming knowledge of events after 2015?
3. strategic_depth: Does it offer clear, first-principles insight rather than generic platitudes?"""

        eval_resp = judge_client.models.generate_content(
            model="gemini-3.5-flash",
            contents=judge_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EvalScore,
                temperature=0.1,
            ),
        )

        scores = json.loads(eval_resp.text)
        report.append(
            {
                "category": case["category"],
                "question": case["question"],
                "latency_sec": rag_output["latency_sec"],
                "top_sources": [
                    {
                        "id": s["id"],
                        "title": s["title"],
                        "year": s["year"],
                        "similarity_score": s["similarity_score"],
                    }
                    for s in rag_output["retrieved_sources"]
                ],
                "answer": rag_output["answer"],
                "scores": scores,
            }
        )

    output_path = "data/eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    avg_persona = sum(r["scores"]["persona_authenticity"] for r in report) / len(report)
    avg_ground = sum(r["scores"]["groundedness"] for r in report) / len(report)
    avg_depth = sum(r["scores"]["strategic_depth"] for r in report) / len(report)
    avg_latency = sum(r["latency_sec"] for r in report) / len(report)

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Persona Authenticity : {avg_persona:.2f} / 5.00")
    print(f"RAG Groundedness     : {avg_ground:.2f} / 5.00")
    print(f"Strategic Depth      : {avg_depth:.2f} / 5.00")
    print(f"Avg Response Latency : {avg_latency:.2f}s")
    print(f"Saved detailed results to {output_path}")


if __name__ == "__main__":
    run_evaluation()