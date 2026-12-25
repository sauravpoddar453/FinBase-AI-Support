import React, { useEffect, useRef } from "react";
import CategoryGrid from "./CategoryGrid";
import ChatMessage from "./ChatMessage";
import LoadingIndicator from "./LoadingIndicator";

export default function ChatWindow({
  messages,
  isLoading,
  onSelectQuestion,
  ttsSupported,
  speakingMessageId,
  onToggleSpeak,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <div className="fb-chat-container">
      {messages.length === 0 ? (
        <CategoryGrid
          onSelectQuestion={onSelectQuestion}
          disabled={isLoading}
        />
      ) : (
        <div className="fb-messages-list">
          {messages.map((msg) => (
            <ChatMessage
              key={msg.id}
              message={msg}
              ttsSupported={ttsSupported}
              speakingMessageId={speakingMessageId}
              onToggleSpeak={onToggleSpeak}
            />
          ))}
          {isLoading && <LoadingIndicator />}
        </div>
      )}
      <div ref={bottomRef} />
    </div>
  );
}
