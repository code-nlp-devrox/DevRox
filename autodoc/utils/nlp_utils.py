import spacy

nlp = spacy.load('en_core_web_sm')

def extract_topics(text):
    # Simple parsing logic; can be enhanced with NLP libraries
    topics = {}
    lines = text.split('\n')
    current_topic = None
    for line in lines:
        if line.strip() == '':
            continue
        if not line.startswith('-'):
            current_topic = line.strip()
            topics[current_topic] = []
        else:
            subtopic = line.replace('-', '').strip()
            if current_topic:
                topics[current_topic].append(subtopic)
    return topics

def compute_similarity(text1, text2):
    doc1 = nlp(text1)
    doc2 = nlp(text2)
    return doc1.similarity(doc2)