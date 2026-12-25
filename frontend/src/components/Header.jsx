import React from "react";

export default function Header({
  isOnline,
  onReset,
  hasMessages,
  onToggleSidebar,
  ttsSupported,
  autoSpeak,
  isSpeaking,
  onToggleAutoSpeak,
  onStopSpeaking,
}) {
  return (
    <header className="fb-topbar">
      <div className="fb-topbar-left">
        <button
          type="button"
          className="fb-menu-btn"
          onClick={onToggleSidebar}
          aria-label="Toggle product topics sidebar"
        >
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <line x1="3" y1="6" x2="21" y2="6" />
            <line x1="3" y1="12" x2="21" y2="12" />
            <line x1="3" y1="18" x2="21" y2="18" />
          </svg>
        </button>
        <div className="fb-topbar-title-group">
          <span className="fb-topbar-title">FinBase AI Support</span>
          <span className="fb-topbar-divider">•</span>
          <span className="fb-topbar-sub">
            Policy-Grounded Assistant
          </span>
        </div>
      </div>

      <div className="fb-topbar-right">
        {ttsSupported && (
          <button
            type="button"
            className={`fb-voice-toggle ${autoSpeak ? "is-active" : ""}`}
            onClick={onToggleAutoSpeak}
            aria-pressed={autoSpeak}
            title={
              autoSpeak
                ? "Auto-speak is enabled for assistant replies"
                : "Enable automatic voice playback for replies"
            }
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              {autoSpeak ? (
                <>
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                </>
              ) : (
                <line x1="23" y1="9" x2="17" y2="15" />
              )}
            </svg>
            <span>{autoSpeak ? "Voice On" : "Voice Off"}</span>
          </button>
        )}

        {isSpeaking && (
          <button
            type="button"
            className="fb-voice-stop-pill"
            onClick={onStopSpeaking}
            title="Stop speaking"
          >
            Stop Audio
          </button>
        )}

        <span
          className={`fb-status-pill ${
            isOnline === null
              ? "is-checking"
              : isOnline
              ? "is-online"
              : "is-offline"
          }`}
        >
          <span className="fb-status-dot" />
          {isOnline === null ? "Connecting" : isOnline ? "Online" : "Offline"}
        </span>

        {hasMessages && (
          <button
            type="button"
            className="fb-topbar-reset"
            onClick={onReset}
            title="Start a fresh conversation"
          >
            New Chat
          </button>
        )}
      </div>
    </header>
  );
}
