"""Prompt builders used by the CAAP stage in the CAAP+ISTM evaluation."""

def anchor_extraction(question: str, answer_format: str) -> str:
    return f'''You are the CONTENT-AWARE ANCHOR PRESERVATION (CAAP) module.
Inspect the image and identify ONLY visual information relevant to answering.
Question:\n{question}\nExpected answer format:\n{answer_format}
Return ONLY JSON: {{"anchors": ["observable visual fact"]}}.
Anchors must be directly observable, relevant, concise, and assumption-free. Do not answer the question.'''

def anchor_validation(question: str, anchors: str) -> str:
    return f'''You are the CAAP ANCHOR VALIDATION module. Inspect the image and verify each candidate anchor.
Question:\n{question}\nCandidate visual anchors:\n{anchors}
Remove unsupported claims, assumptions, and unverifiable interpretations. Return ONLY JSON: {{"validated_anchors": ["verified anchor"]}}. Do not answer the question.'''
