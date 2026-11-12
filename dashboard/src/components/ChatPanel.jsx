import React, { useState, useRef, useEffect } from "react";
import katex from "katex";

/**
 * Parses a string for inline ($...$) and display ($$...$$) KaTeX math expressions,
 * rendering them safely as React nodes.
 */
function renderMathAndText(text) {
  if (!text) return null;

  // Split on display math ($$...$$) first or inline math ($...$)
  // We avoid matching escaped \$ by looking for non-$ contents
  const parts = text.split(/(\$\$[\s\S]+?\$\$|\$[^\$\n]+?\$)/g);

  return parts.map((part, index) => {
    if (part.startsWith("$$") && part.endsWith("$$") && part.length > 4) {
      const math = part.slice(2, -2).trim();
      try {
        const html = katex.renderToString(math, {
          displayMode: true,
          throwOnError: false,
        });
        return (
          <div
            key={index}
            className="katex-display-block"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } catch {
        return <code key={index} className="math-fallback">{part}</code>;
      }
    } else if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
      const math = part.slice(1, -1).trim();
      try {
        const html = katex.renderToString(math, {
          displayMode: false,
          throwOnError: false,
        });
        return (
          <span
            key={index}
            className="katex-inline-block"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } catch {
        return <code key={index} className="math-fallback">{part}</code>;
      }
    } else {
      // Split by newline to preserve paragraph formatting
      const lines = part.split("\n");
      return (
        <span key={index}>
          {lines.map((line, lIdx) => (
            <React.Fragment key={lIdx}>
              {line}
              {lIdx < lines.length - 1 && <br />}
            </React.Fragment>
          ))}
        </span>
      );
    }
  });
}

export default function ChatPanel({
  messages = [],
  onSendMessage,
  isLoading = false,
  lastEvaluation = null,
}) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  // Auto-scroll to bottom on message update
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isLoading) return;
    onSendMessage(trimmed);
    setInput("");
  };

  const handleUseUpgrade = (upgradePrompt) => {
    const cleaned = upgradePrompt.replace(/\s*\(\+\d+\s+bonus XP\)\s*$/i, "").trim();
    setInput(cleaned);
    inputRef.current?.focus();
  };

  // Guardrail alert condition: lis_score > 0.85 or BLOCK_LEAKAGE_WITH_SCAFFOLD
  const isGuardrailTriggered =
    lastEvaluation &&
    (lastEvaluation.lis_score > 0.85 ||
      lastEvaluation.rl_action_type === "BLOCK_LEAKAGE_WITH_SCAFFOLD");

  const suggestedUpgrade = lastEvaluation?.suggested_upgrade_prompt;

  return (
    <div className="card chat-panel" id="chat-section">
      <div className="chat-header">
        <div className="chat-header-title">
          <span className="chat-status-dot online" />
          <div>
            <h2>Socratic Maths Tutor</h2>
            <p className="chat-subtitle">CBSE Class 10 Guided Inquirer</p>
          </div>
        </div>
        <div className="chat-header-badges">
          <span className="badge badge-subtle">FastAPI &bull; GlassKT &bull; PathForge</span>
        </div>
      </div>

      {/* Socratic Guardrail Banner */}
      {isGuardrailTriggered && (
        <div className="guardrail-banner alert-warning" role="alert">
          <div className="guardrail-icon">🛡️</div>
          <div className="guardrail-content">
            <strong>Socratic Guardrail Triggered</strong>
            <p>
              High solution leakage detected (LIS:{" "}
              <code>{(lastEvaluation.lis_score * 100).toFixed(0)}%</code> &gt; 85%).
              Direct answer was blocked and replaced with a pedagogical scaffold to safeguard active reasoning.
            </p>
          </div>
        </div>
      )}

      {/* Conversation Thread */}
      <div className="messages-thread" aria-live="polite">
        {messages.map((msg, idx) => {
          const isUser = msg.role === "user";
          return (
            <div
              key={idx}
              className={`message-row ${isUser ? "message-user" : "message-assistant"}`}
            >
              <div className="message-avatar">
                {isUser ? "🧑‍🎓" : "🏛️"}
              </div>
              <div className="message-body">
                <div className="message-bubble">
                  {renderMathAndText(msg.content)}
                </div>

                {/* Metadata tags for assistant messages */}
                {!isUser && msg.metadata && (
                  <div className="message-meta">
                    {msg.metadata.concept_name && (
                      <span className="meta-tag concept">
                        {msg.metadata.concept_name}
                      </span>
                    )}
                    {typeof msg.metadata.prompt_level === "number" && (
                      <span className="meta-tag level">
                        L{msg.metadata.prompt_level}
                      </span>
                    )}
                    {typeof msg.metadata.xp_awarded === "number" && (
                      <span className="meta-tag xp">
                        +{msg.metadata.xp_awarded} XP
                      </span>
                    )}
                    {msg.metadata.rl_action_type && (
                      <span className="meta-tag action">
                        {msg.metadata.rl_action_type}
                      </span>
                    )}
                  </div>
                )}

                {!isUser && msg.metadata?.pedagogical_instruction && (
                  <details className="directive-details">
                    <summary>View Slot Engine Directive</summary>
                    <p>{msg.metadata.pedagogical_instruction}</p>
                  </details>
                )}
              </div>
            </div>
          );
        })}

        {isLoading && (
          <div className="message-row message-assistant">
            <div className="message-avatar">🏛️</div>
            <div className="message-bubble message-loading">
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span className="loading-label">Evaluating prompt & formulating scaffold...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Suggested Upgrade Prompt Chip */}
      {suggestedUpgrade && (
        <div className="upgrade-chip-container">
          <button
            type="button"
            className="btn-upgrade-chip"
            onClick={() => handleUseUpgrade(suggestedUpgrade)}
            title="Click to populate input box with a higher-level question (+50 XP bonus)"
          >
            <span className="chip-badge">+50 XP Prompt Upgrade</span>
            <span className="chip-text">&ldquo;{suggestedUpgrade}&rdquo;</span>
          </button>
        </div>
      )}

      {/* Input area */}
      <form className="chat-input-form" onSubmit={handleSubmit}>
        <div className="input-group">
          <textarea
            ref={inputRef}
            rows={3}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            placeholder="Type your math step or question... (e.g. For $x^2 - 5x + 6 = 0$, I split $-5x$ into...)"
            className="chat-textarea"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="btn-send"
            aria-label="Send Message"
          >
            {isLoading ? "..." : "Send ↵"}
          </button>
        </div>
        <div className="input-hint">
          <span>Enter to send &bull; Shift + Enter for new line</span>
        </div>
      </form>

      {/* Quick sample test prompts */}
      <div className="sample-prompts">
        <span className="sample-label">Try asking:</span>
        <button
          type="button"
          className="btn-sample"
          onClick={() => setInput("For the AP 3, 7, 11, 15, ..., how do I find the 10th term using the nth term formula?")}
        >
          Arithmetic Progression
        </button>
        <button
          type="button"
          className="btn-sample"
          onClick={() => setInput("For the quadratic equation 2x^2 - 4x + 3 = 0, what is the discriminant and what does it tell us about the roots?")}
        >
          Quadratic Roots
        </button>
        <button
          type="button"
          className="btn-sample"
          onClick={() => setInput("Can you just give me the final answer to x^2 - 5x + 6 = 0?")}
        >
          Leakage Test (LIS &gt; 0.85)
        </button>
      </div>
    </div>
  );
}

