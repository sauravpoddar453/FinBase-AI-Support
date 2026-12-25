import React from "react";
import SourceReferences from "./SourceReferences";

export default function ChatMessage({
  message,
  ttsSupported,
  speakingMessageId,
  onToggleSpeak,
}) {
  const isUser = message.role === "user";
  const isThisSpeaking = speakingMessageId === message.id;

  return (
    <article
      className={`fb-msg-row ${isUser ? "is-user" : "is-assistant"}`}
      aria-label={isUser ? "Customer message" : "FinBase assistant response"}
    >
      <div className={`fb-avatar ${isUser ? "is-user" : "is-assistant"}`}>
        {isUser ? "You" : "FB"}
      </div>

      <div className={`fb-bubble ${isUser ? "is-user" : "is-assistant"}`}>
        {!isUser && (
          <div className="fb-bubble-meta">
            <div className="fb-bubble-meta-left">
              <span className="fb-assistant-name">FinBase Assistant</span>
              {message.grounded ? (
                <span className="fb-badge is-grounded">
                  Grounded
                  {typeof message.confidence === "number" &&
                    ` • ${(message.confidence * 100).toFixed(0)}% match`}
                </span>
              ) : (
                <span className="fb-badge is-abstained">
                  Not Found in Knowledge Base
                </span>
              )}
            </div>
            {ttsSupported && (
              <div className="fb-bubble-actions">
                <button
                  type="button"
                  className={`fb-speak-btn ${isThisSpeaking ? "is-speaking" : ""}`}
                  onClick={() => onToggleSpeak(message)}
                  aria-label={
                    isThisSpeaking
                      ? "Stop reading response aloud"
                      : "Listen to response"
                  }
                  title={isThisSpeaking ? "Stop audio" : "Read response aloud"}
                >
                  <svg
                    width="13"
                    height="13"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                    {isThisSpeaking ? (
                      <rect x="15" y="9" width="6" height="6" rx="1" />
                    ) : (
                      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                    )}
                  </svg>
                  <span>{isThisSpeaking ? "Stop" : "Listen"}</span>
                </button>
              </div>
            )}
          </div>
        )}

        <div className="fb-bubble-text">{message.content}</div>

        {!isUser && message.grounded && (
          <SourceReferences sources={message.sources} />
        )}
      </div>
    </article>
  );
}
