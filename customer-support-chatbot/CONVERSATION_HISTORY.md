# Conversation History Storage

## Current Implementation

The chatbot stores conversation history in the **browser's memory** (client-side JavaScript array). 

### Storage Details:
- **Location**: Browser memory (frontend JavaScript)
- **Format**: Array of message objects `{ role: 'user' | 'assistant', content: string }`
- **Retention**: Only during the current browser session
- **Limit**: Last 5 turns (10 messages: 5 user + 5 assistant)
- **Persistence**: Lost on page refresh or browser close

### History Trimming:
The `trimHistory()` function keeps only the most recent **5 turns** (10 messages) to:
- Stay within LLM context window limits
- Reduce API costs (fewer tokens per request)
- Maintain relevant recent context

### Configuration:
Currently hardcoded to 5 turns. To change:
```javascript
// In public/app.js
trimHistory(5); // Change 5 to desired number of turns
```

## How Much History to Store?

### Recommendations:

1. **Short conversations (current: 5 turns)**
   - Pros: Lower token costs, faster responses, focused context
   - Cons: May lose important earlier context
   - Best for: Simple Q&A, quick support queries

2. **Medium conversations (10-15 turns)**
   - Pros: Better context for multi-step interactions
   - Cons: Higher token costs
   - Best for: Complex support issues, enrollment processes

3. **Long conversations (20+ turns)**
   - Pros: Complete conversation context
   - Cons: Very high token costs, may hit context limits
   - Best for: Detailed consultations

### Token Estimates:
- **5 turns**: ~500-1000 tokens
- **10 turns**: ~1000-2000 tokens  
- **20 turns**: ~2000-4000 tokens

### Best Practices:

1. **Dynamic trimming**: Keep more history for complex conversations
2. **Summarization**: For very long chats, summarize earlier context
3. **Session-based storage**: Store in database with session IDs for persistence
4. **User preference**: Allow users to clear history

## Production Recommendations:

### Option 1: Database Storage (Recommended)
```javascript
// Store in database with:
- conversation_id (UUID)
- user_id (optional)
- messages (JSON array)
- created_at, updated_at
- metadata (source, device, etc.)
```

### Option 2: Session Storage
```javascript
// Use browser sessionStorage for persistence across page refreshes
sessionStorage.setItem('chatHistory', JSON.stringify(history));
```

### Option 3: Local Storage (with expiration)
```javascript
// Use localStorage with TTL for longer persistence
localStorage.setItem('chatHistory', JSON.stringify({
  data: history,
  expires: Date.now() + (24 * 60 * 60 * 1000) // 24 hours
}));
```

## Context Window Considerations:

- **gpt-4o-mini**: ~128K tokens context window
- **gpt-4o**: ~128K tokens context window
- **gpt-3.5-turbo**: ~16K tokens context window

With system prompt (~500 tokens) + context chunks (~500-2000 tokens) + history, you typically use:
- 5 turns: ~2000-3000 tokens total
- 10 turns: ~3000-5000 tokens total
- 20 turns: ~5000-8000 tokens total

