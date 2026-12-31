/**
 * RAG Chatbot — Frontend Application
 *
 * Handles:
 * - Document upload (drag & drop + click)
 * - Document listing and deletion
 * - Chat interface with streaming-like display
 * - Health status monitoring
 */

// ─── API Configuration ──────────────────────────────────────────

const API = {
    documents: {
        upload: '/api/documents/upload',
        list: '/api/documents',
        delete: (id) => `/api/documents/${id}`,
    },
    chat: {
        query: '/api/chat/query',
        stream: '/api/chat/stream',
    },
    health: '/api/health',
};

// Earlier turns sent with each question. The server uses no more than this
// (history_turns and history_answer_chars in app/config.py).
const HISTORY_TURNS = 3;
const HISTORY_ANSWER_CHARS = 2000;

// File type icons mapping
const FILE_ICONS = {
    txt: '📝',
    pdf: '📄',
    docx: '📃',
    xlsx: '📊',
    csv: '📈',
};


// ─── DOM Elements ────────────────────────────────────────────────

const elements = {
    // Document panel
    uploadArea: document.getElementById('upload-area'),
    fileInput: document.getElementById('file-input'),
    uploadProgress: document.getElementById('upload-progress'),
    progressFilename: document.getElementById('progress-filename'),
    progressPercent: document.getElementById('progress-percent'),
    progressBarFill: document.getElementById('progress-bar-fill'),
    progressStatus: document.getElementById('progress-status'),
    documentList: document.getElementById('document-list'),
    docCount: document.getElementById('doc-count'),

    // Chat panel
    chatMessages: document.getElementById('chat-messages'),
    chatWelcome: document.getElementById('chat-welcome'),
    chatForm: document.getElementById('chat-form'),
    chatInput: document.getElementById('chat-input'),
    sendBtn: document.getElementById('send-btn'),
    charCount: document.getElementById('char-count'),

    // Status
    connectionStatus: document.getElementById('connection-status'),
    statDocuments: document.getElementById('stat-documents'),
    statChunks: document.getElementById('stat-chunks'),
    statPinecone: document.getElementById('stat-pinecone'),

    // Modal
    deleteModal: document.getElementById('delete-modal'),
    deleteModalText: document.getElementById('delete-modal-text'),
    deleteCancelBtn: document.getElementById('delete-cancel-btn'),
    deleteConfirmBtn: document.getElementById('delete-confirm-btn'),
};


// ─── Application State ──────────────────────────────────────────

const state = {
    documents: [],
    pendingDeleteId: null,
    isUploading: false,
    isChatting: false,
    history: [], // answered turns, oldest first: { question, answer }
};


// ─── Initialization ─────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    setupUploadHandlers();
    setupChatHandlers();
    setupModalHandlers();
    loadDocuments();
    checkHealth();

    // Periodic health check every 30 seconds
    setInterval(checkHealth, 30000);
});


// ─── Upload Handlers ────────────────────────────────────────────

function setupUploadHandlers() {
    const { uploadArea, fileInput } = elements;

    // Click to upload
    uploadArea.addEventListener('click', () => {
        if (!state.isUploading) fileInput.click();
    });

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
            fileInput.value = ''; // Reset for re-upload of same file
        }
    });

    // Drag & drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('drag-over');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
}

async function handleFileUpload(file) {
    // Validate file type
    const extension = file.name.split('.').pop().toLowerCase();
    const allowedTypes = ['txt', 'pdf', 'docx', 'xlsx', 'csv'];

    if (!allowedTypes.includes(extension)) {
        showNotification(`Unsupported file type: .${extension}. Allowed: ${allowedTypes.join(', ')}`, 'error');
        return;
    }

    // Validate file size (max 50MB)
    const maxSize = 50 * 1024 * 1024;
    if (file.size > maxSize) {
        showNotification('File is too large. Maximum size is 50MB.', 'error');
        return;
    }

    state.isUploading = true;
    showUploadProgress(file.name);

    const formData = new FormData();
    formData.append('file', file);

    try {
        updateProgress(30, 'Uploading file...');

        const response = await fetch(API.documents.upload, {
            method: 'POST',
            body: formData,
        });

        updateProgress(60, 'Processing document...');

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Upload failed');
        }

        updateProgress(90, 'Generating embeddings...');

        const data = await response.json();
        updateProgress(100, 'Complete!');

        showNotification(`"${file.name}" uploaded successfully! (${data.document.chunk_count} chunks created)`, 'success');

        // Refresh document list
        await loadDocuments();
        await checkHealth();

    } catch (error) {
        console.error('Upload error:', error);
        showNotification(`Upload failed: ${error.message}`, 'error');
    } finally {
        state.isUploading = false;
        setTimeout(hideUploadProgress, 1500);
    }
}

function showUploadProgress(filename) {
    elements.uploadProgress.style.display = 'block';
    elements.progressFilename.textContent = filename;
    updateProgress(10, 'Starting upload...');
}

function updateProgress(percent, status) {
    elements.progressPercent.textContent = `${percent}%`;
    elements.progressBarFill.style.width = `${percent}%`;
    elements.progressStatus.textContent = status;
}

function hideUploadProgress() {
    elements.uploadProgress.style.display = 'none';
    elements.progressBarFill.style.width = '0%';
}


// ─── Document Management ────────────────────────────────────────

async function loadDocuments() {
    try {
        const response = await fetch(API.documents.list);
        if (!response.ok) throw new Error('Failed to load documents');

        const data = await response.json();
        state.documents = data.documents;
        renderDocumentList();

    } catch (error) {
        console.error('Load documents error:', error);
        elements.documentList.innerHTML = `
            <div class="document-empty">
                <div class="document-empty-icon">⚠️</div>
                <p>Failed to load documents.<br>Please refresh the page.</p>
            </div>
        `;
    }
}

function renderDocumentList() {
    const { documents } = state;
    const container = elements.documentList;

    elements.docCount.textContent = `${documents.length} file${documents.length !== 1 ? 's' : ''}`;

    if (documents.length === 0) {
        container.innerHTML = `
            <div class="document-empty">
                <div class="document-empty-icon">📂</div>
                <p>No documents uploaded yet.<br>Upload your first file to get started!</p>
            </div>
        `;
        return;
    }

    container.replaceChildren(...documents.map(createDocumentCard));
}

/**
 * Build one document card. The file name is chosen by whoever uploaded the file,
 * so it is only ever set as text or as a property, never put into the markup.
 */
function createDocumentCard(doc) {
    const icon = FILE_ICONS[doc.file_type] || '📄';
    const size = formatFileSize(doc.file_size);
    const date = formatDate(doc.created_at);

    const statusClass = doc.status;
    const statusIcon = doc.status === 'ready' ? '✓' : doc.status === 'processing' ? '⏳' : '✗';

    const template = document.createElement('template');
    template.innerHTML = `
        <div class="document-card" data-doc-id="${doc.id}">
            <div class="doc-icon">${icon}</div>
            <div class="doc-info">
                <div class="doc-name"></div>
                <div class="doc-meta">
                    <span>📏 ${size}</span>
                    <span>🧩 ${doc.chunk_count} chunks</span>
                    <span>📅 ${date}</span>
                </div>
                <div class="doc-status ${statusClass}">${statusIcon} ${doc.status}</div>
            </div>
            <div class="doc-actions">
                <button
                    class="delete-btn"
                    title="Delete document"
                >🗑️</button>
            </div>
        </div>
    `;

    const card = template.content.firstElementChild;
    const name = card.querySelector('.doc-name');
    name.textContent = doc.filename;
    name.title = doc.filename;

    const deleteBtn = card.querySelector('.delete-btn');
    deleteBtn.setAttribute('aria-label', `Delete ${doc.filename}`);
    deleteBtn.addEventListener('click', () => confirmDelete(doc.id, doc.filename));

    return card;
}

function confirmDelete(docId, filename) {
    state.pendingDeleteId = docId;
    elements.deleteModalText.textContent =
        `Are you sure you want to delete "${filename}"? This will permanently remove the document and all its embeddings from the vector database. Deleted content will no longer appear in search results.`;
    elements.deleteModal.style.display = 'flex';
}

function setupModalHandlers() {
    elements.deleteCancelBtn.addEventListener('click', () => {
        elements.deleteModal.style.display = 'none';
        state.pendingDeleteId = null;
    });

    elements.deleteConfirmBtn.addEventListener('click', async () => {
        const docId = state.pendingDeleteId;
        if (!docId) return;

        elements.deleteModal.style.display = 'none';
        elements.deleteConfirmBtn.disabled = true;

        try {
            const response = await fetch(API.documents.delete(docId), {
                method: 'DELETE',
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Deletion failed');
            }

            const data = await response.json();
            showNotification(data.message, 'success');

            await loadDocuments();
            await checkHealth();

        } catch (error) {
            console.error('Delete error:', error);
            showNotification(`Deletion failed: ${error.message}`, 'error');
        } finally {
            state.pendingDeleteId = null;
            elements.deleteConfirmBtn.disabled = false;
        }
    });

    // Close modal on overlay click
    elements.deleteModal.addEventListener('click', (e) => {
        if (e.target === elements.deleteModal) {
            elements.deleteModal.style.display = 'none';
            state.pendingDeleteId = null;
        }
    });
}


// ─── Chat Handlers ──────────────────────────────────────────────

function setupChatHandlers() {
    const { chatForm, chatInput, sendBtn } = elements;

    // Auto-resize textarea
    chatInput.addEventListener('input', () => {
        chatInput.style.height = 'auto';
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';

        const charLength = chatInput.value.length;
        elements.charCount.textContent = `${charLength} / 2000`;

        // Enable/disable send button
        sendBtn.disabled = charLength === 0 || state.isChatting;
    });

    // Handle Enter key (Shift+Enter for new line)
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!sendBtn.disabled) {
                chatForm.dispatchEvent(new Event('submit'));
            }
        }
    });

    // Form submission
    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const question = chatInput.value.trim();
        if (!question || state.isChatting) return;

        await sendMessage(question);
    });
}

async function sendMessage(question) {
    state.isChatting = true;
    elements.sendBtn.disabled = true;

    // Hide welcome screen
    if (elements.chatWelcome) {
        elements.chatWelcome.style.display = 'none';
    }

    // Add user message
    appendMessage('user', question);

    // Clear input
    elements.chatInput.value = '';
    elements.chatInput.style.height = 'auto';
    elements.charCount.textContent = '0 / 2000';

    // Show typing indicator
    const typingId = showTypingIndicator();

    // Earlier turns let the server work out what a follow-up refers to
    const history = state.history.slice(-HISTORY_TURNS);
    let answer = null;

    try {
        // Try streaming endpoint first for faster perceived response
        answer = await sendMessageStreaming(question, history, typingId);
    } catch (streamError) {
        console.warn('Streaming failed, falling back to blocking mode:', streamError);
        // Fallback to blocking endpoint
        try {
            const response = await fetch(API.chat.query, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, history }),
            });

            removeTypingIndicator(typingId);

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Query failed');
            }

            const data = await response.json();
            appendMessage('assistant', data.answer, data.sources, data.rewritten_question, data.unlisted_files, data.rerank_status);
            answer = data.answer;
        } catch (fallbackError) {
            removeTypingIndicator(typingId);
            console.error('Chat error:', fallbackError);
            appendMessage('assistant', `Sorry, I encountered an error: ${fallbackError.message}. Please try again.`);
        }
    } finally {
        // Failed questions are left out, so an error message is never treated as an answer
        if (answer) {
            state.history.push({ question, answer: answer.slice(0, HISTORY_ANSWER_CHARS) });
        }
        state.isChatting = false;
        elements.sendBtn.disabled = elements.chatInput.value.trim().length === 0;

        // Ensure the interface is fully interactive and accessible
        ensureChatInteractive();

        // Restore focus to input for better UX
        setTimeout(() => {
            elements.chatInput.focus();
        }, 100);
    }
}


/**
 * Send a message using the SSE streaming endpoint.
 * Tokens appear progressively in the chat bubble as they arrive.
 * Returns the full answer text.
 */
async function sendMessageStreaming(question, history, typingId) {
    const response = await fetch(API.chat.stream, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history }),
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || 'Stream failed');
    }

    // Remove typing indicator and create the assistant message bubble
    removeTypingIndicator(typingId);

    const messageDiv = document.createElement('div');
    messageDiv.className = 'chat-message assistant';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const textSpan = document.createElement('span');
    textSpan.className = 'streaming-text';

    messageDiv.innerHTML = '<div class="message-avatar ai-avatar">🤖</div>';
    contentDiv.appendChild(textSpan);
    messageDiv.appendChild(contentDiv);
    elements.chatMessages.appendChild(messageDiv);
    scrollToBottom();

    let fullAnswer = '';
    let sources = [];
    let unlistedFiles = [];
    let rerankStatus = null;

    // Read the SSE stream
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // Process complete SSE events (separated by double newline)
        const events = buffer.split('\n\n');
        buffer = events.pop(); // Keep incomplete event in buffer

        for (const event of events) {
            const dataLine = event.trim();
            if (!dataLine.startsWith('data: ')) continue;

            try {
                const data = JSON.parse(dataLine.slice(6));

                if (data.type === 'rewrite') {
                    textSpan.insertAdjacentHTML('beforebegin', buildRewriteHtml(data.question));
                } else if (data.type === 'sources') {
                    sources = data.sources || [];
                } else if (data.type === 'token') {
                    fullAnswer += data.content;
                    // Update the streamed text progressively
                    textSpan.innerHTML = formatMessageContent(fullAnswer);
                    scrollToBottom();
                } else if (data.type === 'unlisted_files') {
                    unlistedFiles = data.names || [];
                } else if (data.type === 'error') {
                    throw new Error(data.message);
                } else if (data.type === 'done') {
                    rerankStatus = data.rerank_status;
                }
            } catch (parseError) {
                if (parseError.message && !parseError.message.includes('JSON')) {
                    throw parseError; // Re-throw non-parse errors
                }
                console.warn('SSE parse error:', parseError);
            }
        }
    }

    // After stream completes, add the file name check and the sources below the answer
    contentDiv.insertAdjacentHTML('beforeend', buildUnlistedFilesHtml(unlistedFiles));
    if (sources.length > 0) {
        const sourcesHtml = buildSourcesHtml(sources, rerankStatus);
        contentDiv.insertAdjacentHTML('beforeend', sourcesHtml);
        scrollToBottom();
    }

    return fullAnswer;
}

/**
 * Show how a follow-up was understood, so a wrong guess is visible to the user.
 */
function buildRewriteHtml(rewrittenQuestion) {
    if (!rewrittenQuestion) return '';
    return `<div class="message-rewrite">Searched for: <span class="rewrite-text">${escapeHtml(rewrittenQuestion)}</span></div>`;
}

/**
 * Warn when the answer names a file that none of its passages came from.
 */
function buildUnlistedFilesHtml(names) {
    if (!names || names.length === 0) return '';
    const list = names.map(escapeHtml).join(', ');
    return `<div class="message-unlisted">⚠️ Named in the answer but not one of its sources: <span class="unlisted-names">${list}</span></div>`;
}

// Why the sources are in search order. Unknown values show nothing.
const NOT_RERANKED_REASONS = new Map([
    ['no_key', 'no reranker is set up'],
    ['not_installed', 'the reranker is not installed'],
    ['timeout', 'the reranker took too long'],
    ['error', 'the reranker failed'],
]);

/**
 * Say when the sources were not reranked, because they look the same either way.
 */
function buildRerankNoteHtml(rerankStatus) {
    const reason = NOT_RERANKED_REASONS.get(rerankStatus);
    return reason ? `<div class="sources-note">In search order: ${reason}.</div>` : '';
}

/**
 * Build the HTML for source references (shared by streaming and blocking modes).
 */
function buildSourcesHtml(sources, rerankStatus = null) {
    if (!sources || sources.length === 0) return '';

    const sourceItems = sources.map(src => `
        <div class="source-item">
            <span class="source-icon">📎</span>
            <div>
                <span class="source-doc-name">${escapeHtml(src.document_name)}</span>
                <span class="source-score">(${(src.relevance_score * 100).toFixed(1)}% match)</span>
                <div class="source-preview">${escapeHtml(src.text_preview)}</div>
            </div>
        </div>
    `).join('');

    return `
        <div class="message-sources">
            <div class="sources-label">📚 Sources</div>
            ${buildRerankNoteHtml(rerankStatus)}
            ${sourceItems}
        </div>
    `;
}

function appendMessage(role, content, sources = [], rewrittenQuestion = null, unlistedFiles = [], rerankStatus = null) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${role}`;

    const avatarClass = role === 'user' ? 'user-avatar' : 'ai-avatar';
    const avatarEmoji = role === 'user' ? '👤' : '🤖';

    const sourcesHtml = buildSourcesHtml(sources, rerankStatus);

    // Format the content (convert markdown-like syntax)
    const formattedContent = formatMessageContent(content);

    messageDiv.innerHTML = `
        <div class="message-avatar ${avatarClass}">${avatarEmoji}</div>
        <div class="message-content">
            ${buildRewriteHtml(rewrittenQuestion)}
            ${formattedContent}
            ${buildUnlistedFilesHtml(unlistedFiles)}
            ${sourcesHtml}
        </div>
    `;

    elements.chatMessages.appendChild(messageDiv);

    // Scroll to bottom - call twice with delays to ensure it works
    scrollToBottom();
    setTimeout(scrollToBottom, 150);
}

function formatMessageContent(content) {
    // Simple markdown-like formatting
    let formatted = escapeHtml(content);

    // Bold: **text**
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Italic: *text*
    formatted = formatted.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Bullet points
    formatted = formatted.replace(/^[-•]\s(.+)/gm, '<li>$1</li>');
    formatted = formatted.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');

    // Numbered lists
    formatted = formatted.replace(/^\d+\.\s(.+)/gm, '<li>$1</li>');

    // Line breaks
    formatted = formatted.replace(/\n/g, '<br>');

    return formatted;
}

function showTypingIndicator() {
    const id = 'typing-' + Date.now();
    const typingDiv = document.createElement('div');
    typingDiv.className = 'chat-message assistant';
    typingDiv.id = id;
    typingDiv.innerHTML = `
        <div class="message-avatar ai-avatar">🤖</div>
        <div class="message-content">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;
    elements.chatMessages.appendChild(typingDiv);
    scrollToBottom();
    return id;
}

function removeTypingIndicator(id) {
    const typing = document.getElementById(id);
    if (typing) typing.remove();
}

function scrollToBottom() {
    setTimeout(() => {
        const container = elements.chatMessages;

        // Ensure overflow-y is set to auto (in case it was changed)
        container.style.overflowY = 'auto';

        // Try multiple scroll strategies for better compatibility
        if (container.lastElementChild) {
            container.lastElementChild.scrollIntoView({ behavior: 'smooth', block: 'end' });
        }

        // Fallback: direct scroll manipulation
        container.scrollTop = container.scrollHeight;
    }, 50); // Small delay to ensure render is complete
}

/**
 * Ensures the chat interface is fully interactive
 * Fixes issues with scrolling and input focus
 */
function ensureChatInteractive() {
    // Make sure messages container is scrollable
    elements.chatMessages.style.overflowY = 'auto';
    elements.chatMessages.style.pointerEvents = 'auto';

    // Make sure input container is accessible
    elements.chatInput.disabled = false;
    elements.chatInput.style.pointerEvents = 'auto';

    // Re-enable send button if there's text
    const hasText = elements.chatInput.value.trim().length > 0;
    elements.sendBtn.disabled = !hasText || state.isChatting;

    // Ensure body and main containers are not blocking scroll
    document.body.style.overflow = 'hidden'; // Keep body overflow hidden
    const mainPanel = document.getElementById('chat-panel');
    if (mainPanel) {
        mainPanel.style.overflow = '';
    }
}


// ─── Health Check ────────────────────────────────────────────────

async function checkHealth() {
    try {
        const response = await fetch(API.health);
        if (!response.ok) throw new Error('Health check failed');

        const data = await response.json();

        // Update connection status
        const statusDot = elements.connectionStatus.querySelector('.status-dot');
        const statusText = elements.connectionStatus.querySelector('.status-text');
        const issues = Array.isArray(data.issues) ? data.issues : [];

        if (!data.pinecone_connected) {
            statusDot.className = 'status-dot disconnected';
            statusText.textContent = 'Disconnected';
            elements.connectionStatus.title = issues.join(' ') || 'Pinecone is disconnected';
        } else if (data.status === 'degraded') {
            statusDot.className = 'status-dot degraded';
            statusText.textContent = 'Degraded';
            elements.connectionStatus.title = issues.join(' ') || 'Search index is degraded';
        } else {
            statusDot.className = 'status-dot connected';
            statusText.textContent = 'Connected';
            elements.connectionStatus.title = '';
        }

        // Update footer stats
        elements.statDocuments.textContent = `📁 ${data.total_documents} document${data.total_documents !== 1 ? 's' : ''}`;
        elements.statChunks.textContent = `🧩 ${data.total_chunks} chunks`;
        if (!data.pinecone_connected) {
            elements.statPinecone.textContent = '🌲 Pinecone: disconnected';
        } else if (data.status === 'degraded') {
            const detail = data.pinecone_vector_count === 0 ? ' (0 vectors)' : '';
            elements.statPinecone.textContent = `🌲 Pinecone: degraded${detail}`;
        } else {
            elements.statPinecone.textContent = '🌲 Pinecone: connected';
        }

    } catch (error) {
        console.error('Health check error:', error);
        const statusDot = elements.connectionStatus.querySelector('.status-dot');
        const statusText = elements.connectionStatus.querySelector('.status-text');
        statusDot.className = 'status-dot disconnected';
        statusText.textContent = 'Error';
    }
}


// ─── Notifications ──────────────────────────────────────────────

function showNotification(message, type = 'info') {
    // Remove existing notification
    const existing = document.querySelector('.notification');
    if (existing) existing.remove();

    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;

    const icons = { success: '✅', error: '❌', info: 'ℹ️', warning: '⚠️' };

    notification.innerHTML = `
        <span class="notification-icon">${icons[type] || icons.info}</span>
        <span class="notification-message">${escapeHtml(message)}</span>
        <button class="notification-close">✕</button>
    `;
    notification.querySelector('.notification-close')
        .addEventListener('click', () => notification.remove());

    // Inject notification styles dynamically (once)
    if (!document.getElementById('notification-styles')) {
        const style = document.createElement('style');
        style.id = 'notification-styles';
        style.textContent = `
            .notification {
                position: fixed;
                top: 72px;
                right: 20px;
                max-width: 440px;
                display: flex;
                align-items: center;
                gap: 12px;
                padding: 14px 20px;
                border-radius: 12px;
                background: rgba(26, 32, 53, 0.95);
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255,255,255,0.1);
                box-shadow: 0 8px 32px rgba(0,0,0,0.4);
                font-size: 0.8125rem;
                color: #f1f5f9;
                z-index: 2000;
                animation: notifSlideIn 0.3s ease;
            }
            .notification-success { border-left: 3px solid #34d399; }
            .notification-error { border-left: 3px solid #f87171; }
            .notification-info { border-left: 3px solid #60a5fa; }
            .notification-warning { border-left: 3px solid #fbbf24; }
            .notification-icon { font-size: 1.1rem; flex-shrink: 0; }
            .notification-message { flex: 1; line-height: 1.4; }
            .notification-close {
                background: none; border: none; color: #64748b;
                cursor: pointer; font-size: 1rem; padding: 4px;
                transition: color 0.15s;
            }
            .notification-close:hover { color: #f1f5f9; }
            @keyframes notifSlideIn {
                from { opacity: 0; transform: translateX(20px); }
                to { opacity: 1; transform: translateX(0); }
            }
        `;
        document.head.appendChild(style);
    }

    document.body.appendChild(notification);

    // Auto-remove after 5 seconds
    setTimeout(() => {
        notification.style.animation = 'notifSlideIn 0.3s ease reverse';
        setTimeout(() => notification.remove(), 300);
    }, 5000);
}


// ─── Utility Functions ──────────────────────────────────────────

function formatFileSize(bytes) {
    const units = ['B', 'KB', 'MB', 'GB'];
    let unitIndex = 0;
    let size = bytes;

    while (size >= 1024 && unitIndex < units.length - 1) {
        size /= 1024;
        unitIndex++;
    }

    return `${size.toFixed(1)} ${units[unitIndex]}`;
}

function formatDate(dateStr) {
    const date = new Date(dateStr);
    const now = new Date();
    const diff = now - date;

    // Less than a minute
    if (diff < 60000) return 'Just now';
    // Less than an hour
    if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`;
    // Less than a day
    if (diff < 86400000) return `${Math.floor(diff / 3600000)}h ago`;
    // Otherwise show date
    return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

/**
 * Escape text for use between HTML tags. Quotes are NOT escaped, so the result is
 * not safe inside an attribute; set those with setAttribute or a property.
 */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
