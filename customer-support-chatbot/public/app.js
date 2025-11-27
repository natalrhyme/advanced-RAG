const chatEl = document.getElementById('chat');
const formEl = document.getElementById('chat-form');
const inputEl = document.getElementById('message');
const sendBtn = document.getElementById('send');
const yearEl = document.getElementById('year');
const suggestionsEl = document.getElementById('suggestions');
if (yearEl) yearEl.textContent = new Date().getFullYear();

/** @type {{ role: 'user' | 'assistant', content: string }[]} */
const history = [];

function trimHistory(maxTurns = 5) {
  const maxMessages = maxTurns * 2; // user+assistant per turn
  if (history.length > maxMessages) {
    const start = history.length - maxMessages;
    history.splice(0, start);
  }
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function formatMessage(text) {
  // First strip markdown formatting but preserve structure
  let cleaned = text
    .replace(/\*\*(.*?)\*\*/g, '$1')      // **bold**
    .replace(/\*(.*?)\*/g, '$1')          // *italic*
    .replace(/__(.*?)__/g, '$1')          // __bold__
    .replace(/_(.*?)_/g, '$1')            // _italic_
    .replace(/`(.*?)`/g, '$1')            // `code`
    .replace(/#{1,6}\s+(.*)/g, '$1')      // headers
    .replace(/\[([^\]]+)\]\([^\)]+\)/g, '$1'); // links

  // Split by line breaks, but also handle inline bullets after colons
  // Example: "by: • Point 1 • Point 2" -> separate into lines
  cleaned = cleaned.replace(/([:\.,;])\s*•\s+/g, '$1\n- '); // Convert inline bullets after punctuation to new lines
  cleaned = cleaned.replace(/([:\.,;])\s*-\s+/g, '$1\n- '); // Same for dashes

  const lines = cleaned.split('\n').map(l => l.trim()).filter(l => l.length > 0);
  const parts = [];
  let currentList = [];
  let inList = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    // Detect list items: starts with •, -, *, +, or numbered
    const isListItem = /^[•\-\*\+]\s+/.test(line) || /^\d+\.\s+/.test(line);
    
    if (isListItem) {
      if (!inList) {
        // Close previous paragraph if any
        if (parts.length > 0 && !parts[parts.length - 1].startsWith('<')) {
          parts.push('</p>');
        }
        inList = true;
        currentList = [];
      }
      // Extract list item text (remove bullet/number prefix)
      const itemText = line.replace(/^[•\-\*\+]\s+/, '').replace(/^\d+\.\s+/, '').trim();
      currentList.push(escapeHtml(itemText));
    } else {
      // Not a list item
      if (inList) {
        // Close current list
        if (currentList.length > 0) {
          parts.push('<ul>');
          currentList.forEach(item => {
            parts.push(`<li>${item}</li>`);
          });
          parts.push('</ul>');
        }
        currentList = [];
        inList = false;
      }
      // Add as paragraph
      if (parts.length === 0 || parts[parts.length - 1] === '</p>' || parts[parts.length - 1].endsWith('</ul>')) {
        parts.push('<p>');
      }
      const escaped = escapeHtml(line);
      if (parts[parts.length - 1] === '<p>') {
        parts[parts.length - 1] = `<p>${escaped}`;
      } else {
        parts[parts.length - 1] += ' ' + escaped;
      }
      parts.push('</p>');
    }
  }

  // Close any remaining list
  if (inList && currentList.length > 0) {
    if (parts.length > 0 && !parts[parts.length - 1].startsWith('<')) {
      parts.push('</p>');
    }
    parts.push('<ul>');
    currentList.forEach(item => {
      parts.push(`<li>${item}</li>`);
    });
    parts.push('</ul>');
  }

  // Clean up: remove empty paragraphs and fix structure
  let html = parts.join('')
    .replace(/<p><\/p>/g, '')
    .replace(/<p>\s*<\/p>/g, '')
    .replace(/(<\/p>)(<p>)/g, '</p>\n$2');

  // If no HTML structure was created, return as plain text paragraph
  if (!html.includes('<ul>') && !html.includes('<p>')) {
    html = `<p>${escapeHtml(cleaned)}</p>`;
  }

  return html;
}

function appendMessage(role, content) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role === 'user' ? 'user' : 'bot'}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  
  if (role === 'assistant') {
    bubble.innerHTML = formatMessage(content);
  } else {
    bubble.textContent = content;
  }
  
  wrap.appendChild(bubble);
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
}

formEl.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = '';
  inputEl.focus();
  appendMessage('user', text);
  history.push({ role: 'user', content: text });
  trimHistory(5);

  // Check for conversation end signals
  const endSignals = ['thanks', 'thank you', 'that\'s all', 'bye', 'goodbye', 'done', 'that\'s it', 'no more questions'];
  const lowerText = text.toLowerCase();
  if (endSignals.some(signal => lowerText.includes(signal)) && !conversationEnded) {
    conversationEnded = true;
  }

  sendBtn.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history })
    });
    const data = await res.json();
    const answer = data.answer || 'Sorry, I could not generate a response.';
    appendMessage('assistant', answer);
    history.push({ role: 'assistant', content: answer });
    trimHistory(5);

    // Show feedback prompt if conversation ended and feedback not given
    if (conversationEnded && !feedbackGiven && (lowerText.includes('thanks') || lowerText.includes('bye') || lowerText.includes('done'))) {
      setTimeout(() => showFeedbackPrompt(), 1000);
    }
  } catch (err) {
    appendMessage('assistant', 'There was an error contacting the server.');
  } finally {
    sendBtn.disabled = false;
  }
});

function showFeedbackPrompt() {
  if (feedbackGiven) return;
  
  const feedbackDiv = document.createElement('div');
  feedbackDiv.id = 'feedback-prompt';
  feedbackDiv.className = 'feedback-prompt';
  feedbackDiv.innerHTML = `
    <p><strong>Quick feedback:</strong> How was your experience today?</p>
    <div class="feedback-buttons">
      <button class="feedback-btn" data-rating="5">😊 Excellent</button>
      <button class="feedback-btn" data-rating="4">🙂 Good</button>
      <button class="feedback-btn" data-rating="3">😐 Okay</button>
      <button class="feedback-btn" data-rating="2">😞 Poor</button>
      <button class="feedback-btn" data-rating="1">😠 Very Poor</button>
    </div>
    <textarea id="feedback-text" placeholder="Optional: Tell us more..." rows="2"></textarea>
    <button id="submit-feedback" class="submit-feedback-btn">Submit</button>
  `;
  chatEl.appendChild(feedbackDiv);
  chatEl.scrollTop = chatEl.scrollHeight;

  // Handle feedback submission
  document.querySelectorAll('.feedback-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const rating = btn.dataset.rating;
      submitFeedback(rating);
    });
  });

  document.getElementById('submit-feedback').addEventListener('click', () => {
    const text = document.getElementById('feedback-text').value.trim();
    submitFeedback(null, text);
  });
}

async function submitFeedback(rating, text = '') {
  feedbackGiven = true;
  const feedbackPrompt = document.getElementById('feedback-prompt');
  if (feedbackPrompt) {
    feedbackPrompt.remove();
  }

  // Send feedback to server
  try {
    await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ rating, text, timestamp: new Date().toISOString() })
    });
  } catch (err) {
    console.error('Failed to send feedback:', err);
  }
  
  appendMessage('assistant', 'Thank you for your feedback! It helps us improve. Have a great day!');
  history.push({ role: 'assistant', content: 'Thank you for your feedback! It helps us improve. Have a great day!' });
}

// Warm welcome - less intrusive
appendMessage('assistant', 'Hi there! Welcome to the AI Masterclass support. I\'m here to help answer any questions you have about the course, enrollment, or content. What would you like to know?');

// Suggested questions - Masterclass specific
const suggested = [
  'What topics are covered in the Masterclass?',
  'How long is the course?',
  'What will I learn in Day 1?',
  'How do I enroll?',
  'What are the prerequisites?'
];

if (suggestionsEl) {
  for (const q of suggested) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chip';
    chip.textContent = q;
    chip.addEventListener('click', () => {
      inputEl.value = q;
      formEl.dispatchEvent(new Event('submit'));
    });
    suggestionsEl.appendChild(chip);
  }
}


