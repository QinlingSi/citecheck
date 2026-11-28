import requests

import xml.etree.ElementTree as ET

from citecheck.text import clean_text

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

def search_pmids(term, retmax=20):
    params = {"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json"}
    r = requests.get(ESEARCH_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]



def fetch_xml(pmids):
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    r = requests.get(EFETCH_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.content



def parse_article(article):
    mc = article.find("MedlineCitation")
    pmid = mc.findtext("PMID")

    pub_date = mc.find("Article/Journal/JournalIssue/PubDate")
    year = pub_date.findtext("Year") or pub_date.findtext("MedlineDate", "")[:4]

    paper = {
        "pmid": pmid,
        "title": clean_text(mc.findtext("Article/ArticleTitle")),
        "journal": mc.findtext("Article/Journal/Title"),
        "year": year,
    }

    sections = []
    for p in mc.findall("Article/Abstract/AbstractText"):
        sections.append({
            "pmid": pmid,
            "label": p.get("Label"),
            "text": clean_text("".join(p.itertext())),
        })

    return paper, sections