import xml.etree.ElementTree as ET

from citecheck.pubmed import parse_article

SAMPLE = """
<PubmedArticle>
  <MedlineCitation>
    <PMID>123</PMID>
    <Article>
      <Journal>
        <JournalIssue>
          <PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate>
        </JournalIssue>
        <Title>Test Journal</Title>
      </Journal>
      <ArticleTitle>A   test
      title</ArticleTitle>
      <Abstract>
        <AbstractText Label="RESULTS">HbA1c fell by <i>0.5</i>%.</AbstractText>
        <AbstractText Label="CONCLUSION">It works.</AbstractText>
      </Abstract>
    </Article>
  </MedlineCitation>
</PubmedArticle>
"""


def test_parse_article():
    paper, sections = parse_article(ET.fromstring(SAMPLE))

    assert paper["pmid"] == "123"
    assert paper["title"] == "A test title"
    assert paper["journal"] == "Test Journal"
    assert paper["year"] == "2019"

    assert len(sections) == 2
    assert sections[0]["label"] == "RESULTS"
    assert sections[0]["text"] == "HbA1c fell by 0.5%."
    assert sections[1]["label"] == "CONCLUSION"