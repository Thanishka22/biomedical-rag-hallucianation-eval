"""
Phase 0: Fetch PubMed abstracts on Biogen's Alzheimer's drugs.

Setup:
  pip install biopython
  (Optional but recommended) Get a free NCBI API key: https://www.ncbi.nlm.nih.gov/account/
  Without a key: 3 requests/sec limit. With a key: 10 requests/sec.

Run:
  python fetch_pubmed.py
"""

from Bio import Entrez
import json
import time
import os

# --- Config ---
Entrez.email = "student.project@example.com"      # required by NCBI, put your real email
Entrez.api_key = None                         # optional: "your_ncbi_api_key_here"

OUTPUT_DIR = "data"
MAX_RESULTS_PER_QUERY = 200

# Narrow, deliberately overlapping queries so we get synonym/acronym collisions
# (this is exactly the stress-test we want for Phase 2 later)
QUERIES = {
    "aducanumab": "aducanumab AND Alzheimer",
    "lecanemab": "lecanemab AND Alzheimer",
    "amyloid_beta_mechanism": "amyloid beta AND Alzheimer AND antibody",
}


def search_pubmed(query, max_results):
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
    record = Entrez.read(handle)
    handle.close()
    return record["IdList"]


def fetch_abstracts(pmid_list):
    """Fetch abstracts in batches to be polite to NCBI's servers."""
    all_records = []
    batch_size = 50
    for i in range(0, len(pmid_list), batch_size):
        batch = pmid_list[i:i + batch_size]
        handle = Entrez.efetch(db="pubmed", id=batch, rettype="abstract", retmode="xml")
        records = Entrez.read(handle)
        handle.close()
        all_records.extend(records["PubmedArticle"])
        time.sleep(0.4)  # stay under rate limit
    return all_records


def parse_article(article):
    try:
        medline = article["MedlineCitation"]
        pmid = str(medline["PMID"])
        article_data = medline["Article"]
        title = str(article_data.get("ArticleTitle", ""))

        abstract_parts = article_data.get("Abstract", {}).get("AbstractText", [])
        abstract = " ".join(str(p) for p in abstract_parts)

        mesh_terms = []
        for mesh in medline.get("MeshHeadingList", []):
            mesh_terms.append(str(mesh["DescriptorName"]))

        year = None
        pub_date = article_data.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
        year = pub_date.get("Year", pub_date.get("MedlineDate", "unknown"))

        return {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "mesh_terms": mesh_terms,
            "year": str(year),
        }
    except Exception as e:
        return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seen_pmids = set()
    all_parsed = []

    for label, query in QUERIES.items():
        print(f"Searching: {label} -> '{query}'")
        pmids = search_pubmed(query, MAX_RESULTS_PER_QUERY)
        print(f"  Found {len(pmids)} PMIDs")

        new_pmids = [p for p in pmids if p not in seen_pmids]
        seen_pmids.update(new_pmids)

        if not new_pmids:
            continue

        articles = fetch_abstracts(new_pmids)
        for a in articles:
            parsed = parse_article(a)
            if parsed and parsed["abstract"]:  # skip abstract-less entries
                parsed["query_label"] = label
                all_parsed.append(parsed)

    print(f"\nTotal unique abstracts with text: {len(all_parsed)}")

    out_path = os.path.join(OUTPUT_DIR, "pubmed_abstracts.json")
    with open(out_path, "w") as f:
        json.dump(all_parsed, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
