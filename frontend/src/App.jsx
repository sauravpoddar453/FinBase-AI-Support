import React, { useRef, useState } from "react";
import ChatInput from "./components/ChatInput";
import ChatWindow from "./components/ChatWindow";
import ErrorMessage from "./components/ErrorMessage";
import Header from "./components/Header";
import Sidebar from "./components/Sidebar";
import { useVoiceAssistant } from "./hooks/useVoiceAssistant";
import {
  checkBackendHealth,
  resetChatSession,
  sendChatMessage,
} from "./services/api";

function createConversationId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `session_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [conversationId, setConversationId] = useState(createConversationId);
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [isOnline, setIsOnline] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const sendQuestionRef = useRef(null);

  const {
    sttSupported,
    ttsSupported,
    isListening,
    isTranscribing,
    isSpeaking,
    speakingMessageId,
    autoSpeak,
    setAutoSpeak,
    startListening,
    stopListening,
    speak,
    stopSpeaking,
  } = useVoiceAssistant({
    onFinalTranscript: (transcript) => {
      sendQuestionRef.current?.(transcript, { clearInput: true });
    },
    onError: (voiceErr) => {
      setError(voiceErr);
    },
  });

  React.useEffect(() => {
    let active = true;
    checkBackendHealth().then((ok) => {
      if (active) setIsOnline(ok);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleSendQuestion = async (rawQuestion, options = {}) => {
    const question = (rawQuestion ?? inputValue).trim();
    if (!question) {
      setError("Please enter a question before sending.");
      return;
    }
    if (isLoading) return;

    stopSpeaking();

    const userMsg = {
      id: `user_${Date.now()}`,
      role: "user",
      content: question,
    };

    setMessages((prev) => [...prev, userMsg]);
    if (rawQuestion === undefined || options.clearInput) {
      setInputValue("");
    }
    setError("");
    setIsLoading(true);

    try {
      const response = await sendChatMessage({
        question,
        conversationId,
      });

      const assistantMsg = {
        id: `assistant_${Date.now()}`,
        role: "assistant",
        content: response.answer,
        sources: response.sources || [],
        grounded: Boolean(response.grounded),
        confidence: response.confidence,
      };

      setMessages((prev) => [...prev, assistantMsg]);
      setIsOnline(true);

      if (autoSpeak && ttsSupported) {
        speak(assistantMsg.content, assistantMsg.id);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong while contacting FinBase AI Support."
      );
    } finally {
      setIsLoading(false);
    }
  };

  sendQuestionRef.current = handleSendQuestion;

  const handleReset = async () => {
    const oldId = conversationId;
    stopListening({ cancel: true });
    stopSpeaking();
    setConversationId(createConversationId());
    setMessages([]);
    setInputValue("");
    setError("");
    await resetChatSession(oldId);
  };

  const handleToggleVoice = () => {
    if (isListening) {
      stopListening();
      return;
    }
    setError("");
    startListening((interim) => {
      setInputValue(interim);
    });
  };

  const handleToggleSpeak = (msg) => {
    if (speakingMessageId === msg.id) {
      stopSpeaking();
    } else {
      speak(msg.content, msg.id);
    }
  };

  return (
    <div className="fb-workspace">
      <Sidebar
        isOnline={isOnline}
        conversationId={conversationId}
        onReset={handleReset}
        hasMessages={messages.length > 0}
        onSelectQuestion={(q) => handleSendQuestion(q)}
        isLoading={isLoading}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="fb-main-column">
        <Header
          isOnline={isOnline}
          onReset={handleReset}
          hasMessages={messages.length > 0}
          onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
          ttsSupported={ttsSupported}
          autoSpeak={autoSpeak}
          isSpeaking={isSpeaking}
          onToggleAutoSpeak={() => {
            if (autoSpeak) stopSpeaking();
            setAutoSpeak((prev) => !prev);
          }}
          onStopSpeaking={stopSpeaking}
        />

        <main className="fb-scroll-area">
          <ChatWindow
            messages={messages}
            isLoading={isLoading}
            onSelectQuestion={(q) => handleSendQuestion(q)}
            ttsSupported={ttsSupported}
            speakingMessageId={speakingMessageId}
            onToggleSpeak={handleToggleSpeak}
          />
        </main>

        <footer className="fb-composer-bar">
          <div className="fb-composer-inner">
            <ErrorMessage error={error} onDismiss={() => setError("")} />
            <ChatInput
              value={inputValue}
              onChange={setInputValue}
              onSubmit={() => handleSendQuestion()}
              disabled={isLoading}
              sttSupported={sttSupported}
              isListening={isListening}
              isTranscribing={isTranscribing}
              onToggleVoice={handleToggleVoice}
            />
          </div>
        </footer>
      </div>
    </div>
  );
}
