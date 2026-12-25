import React from "react";
import { PRODUCT_CATEGORIES, QUICK_PROMPTS } from "../data/categories";

export default function Sidebar({
  isOnline,
  conversationId,
  onReset,
  hasMessages,
  onSelectQuestion,
  isLoading,
  isOpen,
  onClose,
}) {
  const handlePick = (question) => {
    onSelectQuestion(question);
    onClose?.();
  };

  return (
    <>
      {isOpen && (
        <div
          className="fb-sidebar-backdrop"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside className={`fb-sidebar ${isOpen ? "is-open" : ""}`}>
        <div className="fb-sidebar-top">
          <div className="fb-brand">
            <div className="fb-logo" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 2L3 6.5V12.5C3 17.8 6.8 22.6 12 24C17.2 22.6 21 17.8 21 12.5V6.5L12 2Z"
                  fill="currentColor"
                  fillOpacity="0.2"
                  stroke="currentColor"
                  strokeWidth="1.8"
                />
                <path
                  d="M8.5 12.2L10.8 14.5L15.8 9.5"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h1 className="fb-brand-name">FinBase AI Support</h1>
              <span
                className={`fb-status-inline ${
                  isOnline === null
                    ? "is-checking"
                    : isOnline
                    ? "is-online"
                    : "is-offline"
                }`}
              >
                <span className="fb-status-dot" />
                {isOnline === null
                  ? "Connecting..."
                  : isOnline
                  ? "System Online"
                  : "Backend Offline"}
              </span>
            </div>
          </div>

          <button
            type="button"
            className="fb-new-chat-btn"
            onClick={() => {
              onReset();
              onClose?.();
            }}
            disabled={!hasMessages && !isLoading}
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M12 5v14M5 12h14" />
            </svg>
            New Chat / Reset
          </button>
        </div>

        <div className="fb-sidebar-scroll">
          <div className="fb-nav-section">
            <div className="fb-nav-heading">Product Knowledge Base</div>
            <div className="fb-nav-list">
              {PRODUCT_CATEGORIES.map((category) => (
                <button
                  key={category.id}
                  type="button"
                  disabled={isLoading}
                  className="fb-nav-item"
                  onClick={() => handlePick(category.sampleQuestion)}
                  title={category.sampleQuestion}
                >
                  <div className="fb-nav-item-main">
                    <span className="fb-nav-item-title">{category.title}</span>
                    <span className="fb-nav-item-sub">{category.subtitle}</span>
                  </div>
                  <span className="fb-nav-arrow" aria-hidden="true">
                    →
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="fb-nav-section">
            <div className="fb-nav-heading">Quick Verification Prompts</div>
            <div className="fb-quick-list">
              {QUICK_PROMPTS.map((item) => (
                <button
                  key={item.label}
                  type="button"
                  disabled={isLoading}
                  className="fb-quick-link"
                  onClick={() => handlePick(item.question)}
                  title={item.question}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="fb-sidebar-footer">
          <div className="fb-session-meta">
            <span>Session ID</span>
            <code>{conversationId.slice(0, 8)}</code>
          </div>
          <div className="fb-kb-note">6 FinBase Policy Manuals Indexed</div>
        </div>
      </aside>
    </>
  );
}
