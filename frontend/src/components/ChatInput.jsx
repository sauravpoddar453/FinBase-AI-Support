import React from "react";

export default function ChatInput({
  value,
  onChange,
  onSubmit,
  disabled,
  sttSupported,
  isListening,
  isTranscribing,
  onToggleVoice,
}) {
  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!disabled && value.trim()) {
        onSubmit();
      }
    }
  };

  const handleFormSubmit = (event) => {
    event.preventDefault();
    if (!disabled && value.trim()) {
      onSubmit();
    }
  };

  return (
    <form className="fb-input-form" onSubmit={handleFormSubmit}>
      <div className={`fb-input-wrap ${isListening ? "is-listening" : ""}`}>
        <textarea
          className="fb-textarea"
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            isListening
              ? "Listening... speak your question, then click Stop to send"
              : isTranscribing
              ? "Transcribing your voice question..."
              : "Ask about FD rates, UPI refunds, Credit Card fees, Savings slabs, Personal Loans, or KYC..."
          }
          maxLength={2000}
          disabled={disabled || isTranscribing}
          aria-label="Ask a FinBase support question"
        />
        <button
          type="button"
          className={`fb-mic-btn ${isListening ? "is-listening" : ""}`}
          onClick={onToggleVoice}
          disabled={disabled || isTranscribing || !sttSupported}
          aria-label={
            !sttSupported
              ? "Voice input is not supported in this browser"
              : isTranscribing
              ? "Transcribing audio"
              : isListening
              ? "Stop voice recording and send"
              : "Start voice input"
          }
          title={
            !sttSupported
              ? "Voice input requires a browser with microphone support"
              : isTranscribing
              ? "Transcribing speech..."
              : isListening
              ? "Click Stop to finish and send"
              : "Speak your question"
          }
        >
          {isListening ? (
            <>
              <span className="fb-mic-pulse" aria-hidden="true" />
              <span>Stop</span>
            </>
          ) : isTranscribing ? (
            <span>...</span>
          ) : (
            <svg
              width="17"
              height="17"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
              <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
              <line x1="12" y1="19" x2="12" y2="23" />
              <line x1="8" y1="23" x2="16" y2="23" />
            </svg>
          )}
        </button>
        <button
          type="submit"
          className="fb-send-btn"
          disabled={disabled || !value.trim()}
          aria-label="Send message"
        >
          <span>Send</span>
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </div>
      <p className="fb-input-hint">
        Follow-up questions are supported in the active session. Press Enter to
        send, Shift+Enter for a new line.
      </p>
    </form>
  );
}
