import difflib

# Sliding Window Strategy: 2-page character limit (3000 chars)
def create_sliding_window(text, chunk_size=3000, overlap=300):
    """
    Implements a sliding window to preserve context.
    Each window is treated as an independent processing unit.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap # Overlap to preserve context across boundaries
    return chunks

# Knowledge Pyramid Design
class KnowledgePyramid:
    def __init__(self, raw_text):
        self.raw_text = raw_text
        self.summary = self.generate_mock_summary(raw_text)
        self.category = self.assign_rule_based_category(raw_text)
        self.distilled_knowledge = self.extract_mock_keywords(raw_text)

    # Placeholder summarization: First N sentences
    def generate_mock_summary(self, text):
        sentences = text.split('.')
        return sentences[0].strip() + "." if len(sentences) > 0 else text[:50]

    # Rule-based categorization (Category/Theme Label)
    def assign_rule_based_category(self, text):
        keywords = {"finance": "Finance", "money": "Finance", "legal": "Legal", "court": "Legal"}
        for key, val in keywords.items():
            if key in text.lower():
                return val
        return "General Knowledge"

    # Distilled Knowledge: Keyword list (Mocking embeddings)
    def extract_mock_keywords(self, text):
        return [word.strip(",.!") for word in text.split()[:5]]

# Modular Ingestion Pipeline
def run_ingestion_pipeline(document_text):
    # Load -> Apply Sliding Window -> Process Each Chunk -> Build Pyramid -> Store Index
    chunks = create_sliding_window(document_text)
    pyramid_index = [KnowledgePyramid(c) for c in chunks]
    return pyramid_index

# Retrieval Strategy: Simple semantic similarity (Fuzzy Matching)
def retrieve_response(query, pyramid_index):
    best_score = 0
    best_block = None

    for block in pyramid_index:
        # Match query against all pyramid levels
        scores = [
            difflib.SequenceMatcher(None, query.lower(), block.raw_text.lower()).ratio(),
            difflib.SequenceMatcher(None, query.lower(), block.summary.lower()).ratio(),
            difflib.SequenceMatcher(None, query.lower(), block.category.lower()).ratio(),
            difflib.SequenceMatcher(None, query.lower(), " ".join(block.distilled_knowledge).lower()).ratio()
        ]
        
        current_max = max(scores)
        if current_max > best_score:
            best_score = current_max
            best_block = block

    return best_block

if __name__ == "__main__":
    # Test simulation
    raw_doc = "The central bank regulates the money supply. This ensures economic stability. Mathematical logic is used in computing."
    index = run_ingestion_pipeline(raw_doc)
    
    query = "How is the money supply managed?"
    result = retrieve_response(query, index)
    
    print(f"Query: {query}")
    print(f"Result (Raw Text): {result.raw_text}")
    print(f"Level Match (Category): {result.category}")