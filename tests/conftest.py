import os
import sys
from pathlib import Path

# Never hit real APIs in tests: placeholder keys satisfy app.config validation.
os.environ.setdefault("OPENAI_API_KEY", "test-placeholder")
os.environ.setdefault("PINECONE_API_KEY", "test-placeholder")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
