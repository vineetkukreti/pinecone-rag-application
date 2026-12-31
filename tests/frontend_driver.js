/**
 * Runs inside the real page during tests/test_frontend.py, before app.js.
 * Uses the UI the way a person would, then posts what it saw to /test/result.
 */
(() => {
    const violations = [];
    const errors = [];
    document.addEventListener('securitypolicyviolation', (e) => violations.push(e.violatedDirective));
    // Failed resource loads (e.g. the unreachable web fonts) do not bubble to window.
    window.addEventListener('error', (e) => errors.push(e.message));

    const all = (selector) => [...document.querySelectorAll(selector)];
    const one = (selector) => document.querySelector(selector);

    async function until(check, what) {
        const deadline = Date.now() + 5000;
        while (Date.now() < deadline) {
            const value = check();
            if (value) return value;
            await new Promise((resolve) => setTimeout(resolve, 20));
        }
        throw new Error(`timed out waiting for ${what}`);
    }

    async function run() {
        const result = { cards: [], deletions: [] };
        await until(() => all('.document-card').length, 'document cards');

        result.cards = all('.document-card').map((card) => ({
            text: card.querySelector('.doc-name').textContent,
            title: card.querySelector('.doc-name').title,
            label: card.querySelector('.delete-btn')?.getAttribute('aria-label'),
            attributes: card.querySelector('.delete-btn')?.getAttributeNames().sort(),
        }));

        // Click every delete button, but only confirm if the dialog opened.
        for (const card of all('.document-card')) {
            const id = card.dataset.docId;
            const current = one(`[data-doc-id="${id}"]`); // the list is re-rendered after a delete
            const modal = one('#delete-modal');
            current.querySelector('.delete-btn')?.click();
            const opened = modal.style.display === 'flex';
            result.deletions.push({
                id,
                prompt: opened ? one('#delete-modal-text').textContent : null,
            });
            if (!opened) continue;
            one('#delete-confirm-btn').click();
            await until(() => !one(`[data-doc-id="${id}"]`), `deletion of ${id}`);
            await until(() => !one('#delete-confirm-btn').disabled, 'delete to finish');
        }

        const notification = await until(() => one('.notification'), 'notification');
        result.notification = notification.querySelector('.notification-message').textContent;
        notification.querySelector('.notification-close').click();
        result.notificationClosed = !notification.isConnected;

        one('#chat-input').value = 'question';
        one('#chat-form').dispatchEvent(new Event('submit', { cancelable: true }));
        await until(() => one('.source-item'), 'chat sources');
        result.answer = one('.streaming-text').textContent;
        result.sourceName = one('.source-doc-name').textContent;
        result.sourcePreview = one('.source-preview').textContent;

        // Follow-ups: the page must send the answered turns, and only those.
        const ask = async (text) => {
            await until(() => !state.isChatting, 'the previous answer');
            one('#chat-input').value = text;
            one('#chat-form').dispatchEvent(new Event('submit', { cancelable: true }));
            await until(() => !state.isChatting, `an answer to ${text}`);
        };
        for (const text of ['streamed', 'broken', 'blocking', 'fourth', 'fifth']) await ask(text);
        result.rewrites = all('.message-rewrite').map((e) => e.textContent);
        result.rewriteElements = all('.message-rewrite .rewrite-text *').length;

        // One entry per answer that lists sources; null when there is no note.
        result.rerankNotes = all('.message-sources').map(
            (e) => e.querySelector('.sources-note')?.textContent ?? null);

        result.unlisted = all('.unlisted-names').map((e) => e.textContent);
        result.unlistedElements = all('.unlisted-names *').length;

        // Everything so far must have worked without touching the policy.
        result.violations = [...violations];
        result.pwned = Boolean(window.pwned);

        // Second line of defence: markup that does slip through must not run.
        const probe = document.createElement('div');
        probe.innerHTML = '<button onclick="window.probeRan = true"></button>';
        document.body.appendChild(probe);
        probe.firstChild.click();
        await until(() => violations.length > result.violations.length || window.probeRan, 'CSP probe');
        result.inlineHandlerRan = Boolean(window.probeRan);
        return result;
    }

    document.addEventListener('DOMContentLoaded', async () => {
        let result;
        try {
            result = await run();
        } catch (error) {
            result = { failure: String(error) };
        }
        await fetch('/test/result', { method: 'POST', body: JSON.stringify({ ...result, errors }) });
    });
})();
