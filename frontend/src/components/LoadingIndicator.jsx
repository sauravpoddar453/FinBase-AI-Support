import React from "react";

export default function LoadingIndicator() {
  return (
    <div className="fb-msg-row is-assistant" role="status" aria-live="polite">
      <div className="fb-avatar is-assistant">FB</div>
      <div className="fb-bubble is-assistant fb-loading-bubble">
        <div className="fb-typing-dots" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <span className="fb-loading-label">
          Searching FinBase policy documents...
        </span>
      </div>
    </div>
  );
}
