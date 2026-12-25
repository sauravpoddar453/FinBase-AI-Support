import React from "react";
import { FEATURED_STARTERS } from "../data/categories";

export default function CategoryGrid({ onSelectQuestion, disabled }) {
  return (
    <section className="fb-welcome" aria-label="Welcome">
      <div className="fb-welcome-icon" aria-hidden="true">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
          <path
            d="M12 2L3 6.5V12.5C3 17.8 6.8 22.6 12 24C17.2 22.6 21 17.8 21 12.5V6.5L12 2Z"
            fill="currentColor"
            fillOpacity="0.14"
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

      <h2 className="fb-welcome-title">How can we help you today?</h2>
      <p className="fb-welcome-desc">
        Ask any question about FinBase Fixed Deposits, UPI, Credit Cards,
        Savings Accounts, Personal Loans, or KYC. Select a topic on the left or
        start with one below.
      </p>

      <div className="fb-starter-grid">
        {FEATURED_STARTERS.map((item) => (
          <button
            key={item.label}
            type="button"
            disabled={disabled}
            onClick={() => onSelectQuestion(item.question)}
            className="fb-starter-card"
          >
            <span className="fb-starter-tag">{item.label}</span>
            <span className="fb-starter-q">{item.question}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
