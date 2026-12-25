import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudio } from "../services/api";

function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function hasMediaRecorderSupport() {
  return (
    typeof window !== "undefined" &&
    typeof MediaRecorder !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia)
  );
}

function pickSupportedAudioMimeType() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  return (
    candidates.find(
      (mime) =>
        typeof MediaRecorder.isTypeSupported !== "function" ||
        MediaRecorder.isTypeSupported(mime)
    ) || ""
  );
}

function formatTextForSpeech(text) {
  if (!text) return "";
  return text
    .replace(/₹\s*/g, "rupees ")
    .replace(/\bp\.a\./gi, "per annum")
    .replace(/[•*]/g, "")
    .replace(/\n+/g, ". ")
    .replace(/\s+/g, " ")
    .trim();
}

export function useVoiceAssistant({ onFinalTranscript, onError }) {
  const recognitionRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const finalBufferRef = useRef("");
  const maxRecordTimerRef = useRef(null);
  const cancelNextTranscriptionRef = useRef(false);

  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speakingMessageId, setSpeakingMessageId] = useState(null);
  const [autoSpeak, setAutoSpeak] = useState(true);

  const mediaRecorderSupported = hasMediaRecorderSupport();
  const speechRecSupported = Boolean(getSpeechRecognitionCtor());
  const sttSupported = mediaRecorderSupported || speechRecSupported;
  const ttsSupported =
    typeof window !== "undefined" && "speechSynthesis" in window;

  const cleanupMediaStream = useCallback(() => {
    if (maxRecordTimerRef.current) {
      clearTimeout(maxRecordTimerRef.current);
      maxRecordTimerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
  }, []);

  const stopSpeaking = useCallback(() => {
    if (!ttsSupported) return;
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
    setSpeakingMessageId(null);
  }, [ttsSupported]);

  const speak = useCallback(
    (text, messageId = null) => {
      if (!ttsSupported || !text) return;
      window.speechSynthesis.cancel();

      const utterance = new SpeechSynthesisUtterance(formatTextForSpeech(text));
      utterance.lang = "en-IN";
      utterance.rate = 1.0;
      utterance.pitch = 1.0;

      const voices = window.speechSynthesis.getVoices();
      const preferred =
        voices.find((v) => v.lang === "en-IN") ||
        voices.find((v) => v.lang.startsWith("en"));
      if (preferred) {
        utterance.voice = preferred;
      }

      utterance.onstart = () => {
        setIsSpeaking(true);
        setSpeakingMessageId(messageId);
      };
      utterance.onend = () => {
        setIsSpeaking(false);
        setSpeakingMessageId(null);
      };
      utterance.onerror = () => {
        setIsSpeaking(false);
        setSpeakingMessageId(null);
      };

      window.speechSynthesis.speak(utterance);
    },
    [ttsSupported]
  );

  const stopListening = useCallback(
    ({ cancel = false } = {}) => {
      cancelNextTranscriptionRef.current = cancel;

      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          cleanupMediaStream();
        }
      } else {
        cleanupMediaStream();
      }

      if (recognitionRef.current) {
        try {
          if (cancel) {
            recognitionRef.current.abort();
          } else {
            recognitionRef.current.stop();
          }
        } catch {
          // Ignore stop errors if already ended
        }
      }
      setIsListening(false);
    },
    [cleanupMediaStream]
  );

  const startSpeechRecognitionFallback = useCallback(
    (onInterim) => {
      const Recognition = getSpeechRecognitionCtor();
      if (!Recognition) {
        onError?.(
          "Voice input is not supported in this browser. Try Chrome, Edge, or Safari."
        );
        return;
      }

      finalBufferRef.current = "";
      const recognition = new Recognition();
      recognition.lang = "en-IN";
      recognition.interimResults = true;
      recognition.continuous = false;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => setIsListening(true);
      recognition.onresult = (event) => {
        let interim = "";
        let finalized = "";
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const transcript = event.results[i][0]?.transcript || "";
          if (event.results[i].isFinal) {
            finalized += `${transcript} `;
          } else {
            interim += transcript;
          }
        }
        if (finalized) {
          finalBufferRef.current = `${finalBufferRef.current} ${finalized}`.trim();
        }
        const combined = `${finalBufferRef.current} ${interim}`.trim();
        if (combined) {
          onInterim?.(combined);
        }
      };

      recognition.onerror = (event) => {
        setIsListening(false);
        if (event.error === "not-allowed") {
          onError?.(
            "Microphone permission denied. Please allow mic access in your browser."
          );
        } else if (event.error === "no-speech") {
          onError?.("No speech detected. Please try speaking again.");
        } else if (event.error === "network") {
          onError?.(
            "Browser cloud speech recognition could not connect. Please allow MediaRecorder microphone access or type your question."
          );
        } else if (event.error !== "aborted") {
          onError?.(`Voice input error: ${event.error}`);
        }
      };

      recognition.onend = () => {
        setIsListening(false);
        const text = finalBufferRef.current.trim();
        finalBufferRef.current = "";
        if (text) {
          onFinalTranscript?.(text);
        }
      };

      recognitionRef.current = recognition;
      try {
        recognition.start();
      } catch {
        setIsListening(false);
        onError?.("Could not start microphone. Please try again.");
      }
    },
    [onError, onFinalTranscript]
  );

  const startListening = useCallback(
    async (onInterim) => {
      if (!sttSupported) {
        onError?.(
          "Voice input is not supported in this browser. Try Chrome, Edge, or Safari."
        );
        return;
      }

      stopSpeaking();
      cancelNextTranscriptionRef.current = false;

      if (!mediaRecorderSupported) {
        startSpeechRecognitionFallback(onInterim);
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: true,
        });
        mediaStreamRef.current = stream;
        audioChunksRef.current = [];

        const preferredMime = pickSupportedAudioMimeType();
        const recorder = preferredMime
          ? new MediaRecorder(stream, { mimeType: preferredMime })
          : new MediaRecorder(stream);

        recorder.ondataavailable = (event) => {
          if (event.data && event.data.size > 0) {
            audioChunksRef.current.push(event.data);
          }
        };

        recorder.onerror = () => {
          cleanupMediaStream();
          setIsListening(false);
          onError?.("Microphone recording failed. Please try again.");
        };

        recorder.onstop = async () => {
          cleanupMediaStream();
          setIsListening(false);

          if (cancelNextTranscriptionRef.current) {
            cancelNextTranscriptionRef.current = false;
            audioChunksRef.current = [];
            return;
          }

          const mimeType =
            recorder.mimeType || preferredMime || "audio/webm";
          const audioBlob = new Blob(audioChunksRef.current, {
            type: mimeType,
          });
          audioChunksRef.current = [];

          if (!audioBlob.size) {
            onError?.("No speech detected. Please try speaking again.");
            return;
          }

          setIsTranscribing(true);
          try {
            const transcript = await transcribeAudio({ audioBlob });
            if (!transcript) {
              onError?.("No clear speech detected. Please try speaking again.");
              return;
            }
            onInterim?.(transcript);
            onFinalTranscript?.(transcript);
          } catch (err) {
            onError?.(
              err instanceof Error
                ? err.message
                : "Could not transcribe voice input. Please try again."
            );
          } finally {
            setIsTranscribing(false);
          }
        };

        mediaRecorderRef.current = recorder;
        recorder.start(250);
        setIsListening(true);

        // Safety stop at 30 seconds so recordings stay fast and within payload limits
        maxRecordTimerRef.current = setTimeout(() => {
          if (recorder.state !== "inactive") {
            recorder.stop();
          }
        }, 30000);
      } catch (err) {
        cleanupMediaStream();
        setIsListening(false);
        const name = err?.name || "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          onError?.(
            "Microphone permission denied. Click the lock/mic icon in your browser address bar to allow microphone access."
          );
        } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          onError?.(
            "No microphone device detected. Please connect a microphone or type your question."
          );
        } else if (name === "NotReadableError") {
          onError?.(
            "Microphone is busy in another app. Close other audio apps and try again."
          );
        } else {
          onError?.(
            "Could not access microphone in this browser. Try opening http://localhost:5173 in Chrome or Edge."
          );
        }
      }
    },
    [
      cleanupMediaStream,
      mediaRecorderSupported,
      onError,
      onFinalTranscript,
      startSpeechRecognitionFallback,
      stopSpeaking,
      sttSupported,
    ]
  );

  useEffect(() => {
    return () => {
      cancelNextTranscriptionRef.current = true;
      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          // Ignore cleanup errors
        }
      }
      cleanupMediaStream();
      if (recognitionRef.current) {
        try {
          recognitionRef.current.abort();
        } catch {
          // Ignore cleanup errors
        }
      }
      if (ttsSupported) {
        window.speechSynthesis.cancel();
      }
    };
  }, [cleanupMediaStream, ttsSupported]);

  return {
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
  };
}
