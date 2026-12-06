import json
import re
from pathlib import Path
from pypdf import PdfReader

DATA_DIR = Path("data")
OUTPUT_CORPUS = DATA_DIR / "lky_corpus.json"

PDF_METADATA = [
    {
        "filename": "National Day Rally Speech 13 Aug 1977.pdf",
        "title": "National Day Rally Speech at the National Theatre (1977)",
        "source": "National Archives of Singapore (NAS) — Speeches & Press Releases",
        "year": 1977,
        "topic": "National Resilience, Economy & Governance",
    },
    {
        "filename": "National Day Rally Speech 16 Aug 1981.pdf",
        "title": "National Day Cultural Show and Rally Speech (1981)",
        "source": "National Archives of Singapore (NAS) — Speeches & Press Releases",
        "year": 1981,
        "topic": "Productivity, Work Ethic & Nation Building",
    },
    {
        "filename": "lky19681008.pdf",
        "title": "Official Opening of the New P.S.A. Blair Plain Housing Estate",
        "source": "National Archives of Singapore (NAS) — Singapore Ministry of Culture",
        "year": 1968,
        "topic": "Public Housing & Urban Transformation",
    },
    {
        "filename": "lky19651108.pdf",
        "title": "Opening Ceremony of Everton Park Housing Estate",
        "source": "National Archives of Singapore (NAS) — Singapore Ministry of Culture",
        "year": 1965,
        "topic": "Public Housing & Post-Independence Stability",
    },
    {
        "filename": "lky19700807.pdf",
        "title": "National Celebrations at Katong Community Centre, Tanjong Rhu Housing Estate",
        "source": "National Archives of Singapore (NAS) — Singapore Ministry of Culture",
        "year": 1970,
        "topic": "Community Cohesion & Home Ownership",
    },
]

CORE_MEMOIR_PRINCIPLES = [
    {
        "id": "MEMOIR-001",
        "title": "From Third World to First — Home Ownership & Political Stability",
        "source": "From Third World to First: The Singapore Story (1965-2000), Chapter 7",
        "year": 2000,
        "topic": "Public Housing & Nation Building",
        "content": (
            "My primary preoccupation was to give every citizen a stake in the country and its future. "
            "I wanted a home-owning society. I had seen how voters in capital cities always tended to vote "
            "against the government of the day and was determined that our householders should become homeowners, "
            "otherwise we would not have political stability. When citizens own their homes through HDB and CPF, "
            "they hold a tangible asset that grows with the nation's prosperity."
        ),
    },
    {
        "id": "MEMOIR-002",
        "title": "Geopolitics of US-China Relations and Small States",
        "source": "Lee Kuan Yew: The Grand Master's Insights on China, the United States, and the World",
        "year": 2013,
        "topic": "Geopolitics & Foreign Policy",
        "content": (
            "Small states cannot afford illusions about international relations. The world is governed by the "
            "balance of power, not sentiment. In Asia, the rise of China is a fundamental shift in the global "
            "equilibrium, yet the United States remains indispensable for regional stability. Small nations like "
            "Singapore must remain useful, maintain credible deterrence, and never be forced into choosing one "
            "superpower over the other as a vassal. Be friends with both, and keep your own house strong."
        ),
    },
    {
        "id": "MEMOIR-003",
        "title": "Meritocracy, Integrity, and Long-Term Leadership",
        "source": "Address to the Singapore Civil Service & Memoirs",
        "year": 1965,
        "topic": "Leadership & Meritocracy",
        "content": (
            "If you want a country to succeed, you must have a system where the best man or woman gets the job "
            "regardless of race, language, or religion. Once you compromise on meritocracy or tolerate even petty "
            "corruption, the entire edifice rots from the top. A leader must have the iron in him to make unpopular "
            "decisions that will be proven right five or ten years down the road, rather than chasing cheap applause today."
        ),
    },
    {
        "id": "MEMOIR-004",
        "title": "Reflections on Personal Discipline, Health, and Resilience",
        "source": "Hard Truths to Keep Singapore Going",
        "year": 2011,
        "topic": "Life Philosophy & Discipline",
        "content": (
            "Life is not a smooth highway; it is a series of tests of character and endurance. You must keep your "
            "mind sharp and your body fit—I exercised every single day even in my eighties because without physical "
            "stamina, mental willpower falters. Do not whine when circumstances are unfair. Assess the reality "
            "objectively, adapt your strategy, and execute with relentless discipline."
        ),
    },
]


def clean_extracted_text(raw_text: str) -> str:
    # Rapikan spasi berlebih, baris baru terputus, dan nomor halaman arsip
    text = re.sub(r"\s+", " ", raw_text)
    text = re.sub(r"National Archives of Singapore.*", "", text, flags=re.IGNORECASE)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 850, overlap: int = 150) -> list[str]:
    words = text.split()
    if len(words) <= 120:
        return [text] if len(words) > 25 else []

    chunks = []
    step = max(1, (chunk_size - overlap) // 5)  # estimasi ~5 huruf per kata
    word_window = chunk_size // 5

    for i in range(0, len(words), step):
        segment = " ".join(words[i : i + word_window]).strip()
        if len(segment.split()) >= 35:
            chunks.append(segment)
        if i + word_window >= len(words):
            break
    return chunks


def build_corpus():
    corpus = []
    chunk_counter = 1

    for meta in PDF_METADATA:
        pdf_path = DATA_DIR / meta["filename"]
        if not pdf_path.exists():
            print(f"[WARNING] File tidak ditemukan: {pdf_path}")
            continue

        reader = PdfReader(str(pdf_path))
        full_text = ""
        for page in reader.pages:
            extracted = page.extract_text() or ""
            full_text += " " + extracted

        cleaned = clean_extracted_text(full_text)
        chunks = chunk_text(cleaned)
        print(f"[OK] {meta['filename']} -> {len(reader.pages)} halaman, {len(chunks)} chunks")

        for idx, chunk in enumerate(chunks, start=1):
            corpus.append(
                {
                    "id": f"NAS-{chunk_counter:03d}",
                    "title": f"{meta['title']} (Part {idx})",
                    "source": meta["source"],
                    "year": meta["year"],
                    "topic": meta["topic"],
                    "origin_type": "Official NAS Speech Transcript",
                    "content": chunk,
                }
            )
            chunk_counter += 1

    for item in CORE_MEMOIR_PRINCIPLES:
        entry = dict(item)
        entry["origin_type"] = "Curated Memoir & Interview Excerpt"
        corpus.append(entry)

    with open(OUTPUT_CORPUS, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    print(f"\nSelesai! Total {len(corpus)} potongan dokumen tersimpan di {OUTPUT_CORPUS}")


if __name__ == "__main__":
    build_corpus()