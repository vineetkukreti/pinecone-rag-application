import os
import time
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("INDEX_NAME", "dev-rag-index")

if not api_key:
    print("❌ PINECONE_API_KEY not found in environment")
    exit(1)

pc = Pinecone(api_key=api_key)

print(f"🌲 Connecting to Pinecone...")
existing_indexes = [idx.name for idx in pc.list_indexes()]

if index_name in existing_indexes:
    print(f"⚠️  Found existing index '{index_name}' with incorrect dimensions.")
    print(f"🗑️  Deleting index '{index_name}'...")
    pc.delete_index(index_name)
    print(f"✅ Index '{index_name}' deleted.")
    print("⏳ Waiting 10 seconds for deletion to propagate...")
    time.sleep(10)
else:
    print(f"ℹ️  Index '{index_name}' does not exist. Nothing to delete.")

print("🚀 Ready to restart the application!")
