import React, { useState } from "react";

export default function SourceReferences({ sources }) {
  const [copiedIndex, setCopiedIndex] = useState(null);
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (!sources || sources.length === 0) {
    return null;
  }

  const handleSourceClick = async (source, idx) => {
    setExpandedIndex((prev) => (prev === idx ? null : idx));
    const citationText = `${source.document} — ${source.section} (Page ${source.page})`;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(citationText);
        setCopiedIndex(idx);
        setTimeout(() => {
          setCopiedIndex((curr) => (curr === idx ? null : curr));
        }, 1800);
      }
    } catch {
      // Clipboard optional; toggle expand still provides visual feedback
    }
  };

  return (
    <div className="fb-sources" aria-label="Source Citations">
      <div className="fb-sources-header">
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          aria-hidden="true"
        >
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <polyline points="14 2 14 8 20 8" />
        </svg>
        <span>Verified Sources ({sources.length})</span>
      </div>

      <div className="fb-source-list">
        {sources.map((src, idx) => {
          const isCopied = copiedIndex === idx;
          const isExpanded = expandedIndex === idx;
          return (
            <button
              key={`${src.document}-${src.section}-${src.page}-${idx}`}
              type="button"
              onClick={() => handleSourceClick(src, idx)}
              className={`fb-source-card ${isExpanded ? "is-expanded" : ""}`}
              title="Click to inspect and copy citation"
            >
              <div className="fb-source-top">
                <span className="fb-source-doc">{src.document}</span>
                <span className="fb-source-page">Page {src.page}</span>
              </div>
              <div className="fb-source-section">{src.section}</div>
              {(isExpanded || isCopied) && (
                <div className="fb-source-meta-note">
                  {isCopied
                    ? "Citation copied to clipboard"
                    : `Reference: ${src.document} • ${src.section} • p.${src.page}`}
                </div>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
