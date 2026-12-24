import json
from pathlib import Path


def main():

    chunks = json.loads(
        Path("data/processed/chunks_token.json")
        .read_text(encoding="utf-8")
    )

    visuals = json.loads(
        Path("data/processed/visual_evidence.json")
        .read_text(encoding="utf-8")
    )

    keywords = {
        "P01": ["decomposition", "overhead"],
        "P02": ["multi-semantic index"],
        "P03": ["document information gain"],
        "P04": ["limited benefit"],
        "P05": ["contextual information", "limitation"],
        "P06": ["DOS RAG"],
        "P07": ["adaptive judge bar"],
        "P08": ["RankLLaMA"]
    }

    for paper_id, terms in keywords.items():

        print("\n" + "=" * 60)
        print("PAPER:", paper_id)

        matches = [
            chunk for chunk in chunks
            if chunk["paper_id"] == paper_id
            and any(
                term.lower() in chunk["text"].lower()
                for term in terms
            )
        ]

        for chunk in matches[:6]:

            print("\nChunk:", chunk["chunk_id"])
            print("Evidence:", chunk["text"])

    target_visuals = {
        "P05_p2_figure_2",
        "P02_p3_figure_2",
        "P01_p1_figure_1",
        "P08_p3_table_1"
    }

    print("\n========== VISUAL EVIDENCE ==========")

    for visual in visuals:

        if visual["visual_id"] in target_visuals:

            print("\nVisual:", visual["visual_id"])
            print("Caption:", visual["caption"])
            print("Image:", visual["image_path"])
            print("Table rows:", visual.get("table_rows"))

    print("\nTotal text chunks:", len(chunks))
    print("Total visual records:", len(visuals))


if __name__ == "__main__":
    main()
