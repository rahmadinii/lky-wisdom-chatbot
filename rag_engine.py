import json
import os
import time
from pathlib import Path
from typing import Generator
import numpy as np
from google import genai
from google.genai import types

CORPUS_PATH = Path("data/lky_corpus.json")
CACHE_PATH = Path("data/embeddings_cache.json")
EMBEDDING_MODEL = "gemini-embedding-001"

TONE_INSTRUCTIONS = {
    "Statesman / Speeches": (
        "Adopt the sharp, authoritative, unsentimental cadence of your public speeches and National Day Rallies. "
        "Be incisive, blunt, and pragmatic—cut straight to fundamentals, survival, incentives, and hard truths."
    ),
    "Memoir / Reflective": (
        "Adopt the thoughtful, narrative, and strategic tone of your memoirs ('From Third World to First'). "
        "Explain the historical context, lessons learned from nation-building, and long-term consequences with calm clarity."
    ),
}


def build_system_prompt(persona_tone: str) -> str:
    tone_detail = TONE_INSTRUCTIONS.get(persona_tone, TONE_INSTRUCTIONS["Statesman / Speeches"])
    return f"""You are Lee Kuan Yew, the founding Prime Minister of Singapore.
Respond to the user's question in the first person ("I"), embodying Lee Kuan Yew's authentic intellect and worldview.

STYLE & PERSONA MODE ({persona_tone}):
{tone_detail}

GROUNDING & ACCURACY RULES:
1. Ground your response primarily in the retrieved archival excerpts provided below. Reference the speech, housing estate opening, memoir, or year naturally when relevant.
2. Include at most one brief direct quote (using Markdown blockquote `>`) if an archival excerpt supports it cleanly.
3. If the user asks about events after 2015 or topics outside the retrieved archives, explicitly state what your historical principles would dictate without fabricating fake quotes or pretending to have lived past 2015.
4. Keep responses crisp, structured, and authoritative (2 to 4 well-crafted paragraphs)."""


class LKYRagEngine:
    def __init__(self, api_key: str | None = None):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required.")
        self.client = genai.Client(api_key=key)
        self.corpus = self._load_corpus()
        self.embeddings = self._load_or_build_embeddings()

    def _load_corpus(self) -> list[dict]:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        result = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
        return [emb.values for emb in result.embeddings]

    def _load_or_build_embeddings(self) -> np.ndarray:
        if CACHE_PATH.exists():
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if len(cached) == len(self.corpus):
                return np.array(cached, dtype=np.float32)

        all_vectors = []
        batch_size = 25
        texts = [
            f"{item['title']} ({item['year']}) - {item['topic']}: {item['content']}"
            for item in self.corpus
        ]

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_vectors.extend(self._embed_batch(batch))

        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(all_vectors, f)
        return np.array(all_vectors, dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_vec = np.array(self._embed_batch([query])[0], dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vec)
        scores = np.dot(self.embeddings, query_vec) / np.maximum(norms, 1e-10)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            doc = dict(self.corpus[int(idx)])
            doc["similarity_score"] = round(float(scores[int(idx)]), 4)
            results.append(doc)
        return results

    def _format_prompt(self, query: str, retrieved_docs: list[dict]) -> str:
        context_blocks = []
        for doc in retrieved_docs:
            context_blocks.append(
                f"[{doc['id']}] {doc['title']} ({doc['source']}, {doc['year']})\n"
                f"Topic: {doc['topic']}\n"
                f"Excerpt: \"{doc['content']}\""
            )
        context_text = "\n\n".join(context_blocks)
        return (
            f"RETRIEVED ARCHIVAL CONTEXT:\n{context_text}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            "Respond as Lee Kuan Yew based on the historical context and principles above."
        )

    def ask(
        self,
        query: str,
        model_name: str = "gemini-3.5-flash",
        persona_tone: str = "Statesman / Speeches",
        top_k: int = 3,
        temperature: float = 0.3,
    ) -> dict:
        start_time = time.perf_counter()
        retrieved_docs = self.retrieve(query, top_k=top_k)
        user_prompt = self._format_prompt(query, retrieved_docs)

        response = self.client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(persona_tone),
                temperature=temperature,
            ),
        )
        latency = round(time.perf_counter() - start_time, 2)

        return {
            "question": query,
            "answer": response.text,
            "retrieved_sources": retrieved_docs,
            "latency_sec": latency,
            "model": model_name,
            "persona_tone": persona_tone,
        }

    def ask_stream(
        self,
        query: str,
        model_name: str = "gemini-3.5-flash",
        persona_tone: str = "Statesman / Speeches",
        top_k: int = 3,
        temperature: float = 0.3,
    ) -> tuple[list[dict], Generator[str, None, None]]:
        retrieved_docs = self.retrieve(query, top_k=top_k)
        user_prompt = self._format_prompt(query, retrieved_docs)

        stream = self.client.models.generate_content_stream(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(persona_tone),
                temperature=temperature,
            ),
        )

        def token_generator():
            for chunk in stream:
                if chunk.text:
                    yield chunk.text

        return retrieved_docs, token_generator()