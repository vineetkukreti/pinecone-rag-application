#!/bin/bash

# RAG Chatbot Startup Script
# Automatically handles dependencies and port conflicts

set -e

echo "🚀 Starting RAG Chatbot..."

# 1. Kill any process running on port 8000
if lsof -Pi :8000 -sTCP:LISTEN -t >/dev/null ; then
    echo "⚠️  Port 8000 is busy. Killing the process..."
    fuser -k 8000/tcp >/dev/null 2>&1
    echo "✅ Port 8000 cleared."
fi

# 2. Check/Install uv (Package Manager)
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# 3. Sync dependencies (Fastest way)
echo "⚡ Syncing dependencies..."
uv sync

# 4. Check .env
if [ ! -f ".env" ]; then
    echo "❌ Error: .env file not found!"
    exit 1
fi

echo ""
echo "✅ Environment ready!"
echo "🌐 Starting server on http://localhost:8000"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 5. Run application
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000
