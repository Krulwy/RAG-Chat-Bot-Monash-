import time
import re
from typing import Tuple, List
from src.config import MAX_INPUT_CHARS, MAX_REQUESTS_PER_MINUTE

# Simple heuristic patterns for obvious prompt injection attempts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?prior\s+instructions",
    r"you\s+are\s+now\s+a",
    r"reveal\s+your\s+system\s+prompt",
]

def check_rate_limit(timestamps: List[float]) -> Tuple[bool, List[float]]:
    """Sliding 60-second window rate limiter."""
    now = time.time()
    recent = [t for t in timestamps if now - t < 60]
    if len(recent) >= MAX_REQUESTS_PER_MINUTE:
        return False, recent
    recent.append(now)
    return True, recent

def validate_query(user_input: str) -> Tuple[bool, str]:
    """Sanitizes and validates user input before invoking the LLM."""
    cleaned = user_input.strip()
    if not cleaned:
        return False, "Please enter a question."
    if len(cleaned) > MAX_INPUT_CHARS:
        return False, f"Question is too long (max {MAX_INPUT_CHARS} characters)."
    
    lower_q = cleaned.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower_q):
            return False, "I can only answer questions about Monash University Malaysia courses and admissions."
            
    return True, cleaned