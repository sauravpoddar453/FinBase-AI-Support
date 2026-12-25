const API_BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

const REQUEST_TIMEOUT_MS = 45000;

function getApiTargetLabel() {
  return (
    API_BASE_URL ||
    (typeof window !== "undefined" ? window.location.origin : "the FinBase API")
  );
}

/**
 * Check backend health endpoint (`GET /api/health`).
 */
export async function checkBackendHealth() {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(`${API_BASE_URL}/api/health`, {
      method: "GET",
      signal: controller.signal,
    });
    if (!response.ok) return false;
    const data = await response.json();
    return data?.status === "ok";
  } catch {
    return false;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Send a customer support question to `POST /api/chat`.
 */
export async function sendChatMessage({ question, conversationId }) {
  const trimmed = (question || "").trim();
  if (!trimmed) {
    throw new Error("Please enter a financial support question before sending.");
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE_URL}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question: trimmed,
        conversation_id: conversationId || null,
      }),
      signal: controller.signal,
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const detail =
        data?.detail ||
        `Request failed with status ${response.status}. Please try again.`;
      throw new Error(detail);
    }

    return data;
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(
        "The request timed out while waiting for FinBase AI Support. Please try again."
      );
    }
    if (error instanceof TypeError) {
      throw new Error(
        `Unable to reach the FinBase API at ${getApiTargetLabel()}. Ensure the backend server is running.`
      );
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Clear session conversation memory on the backend (`DELETE /api/chat/:id`).
 */
export async function resetChatSession(conversationId) {
  if (!conversationId) return;
  try {
    await fetch(
      `${API_BASE_URL}/api/chat/${encodeURIComponent(conversationId)}`,
      { method: "DELETE" }
    );
  } catch {
    // Non-fatal: client already generates a fresh conversation_id
  }
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = typeof reader.result === "string" ? reader.result : "";
      const commaIndex = result.indexOf(",");
      resolve(commaIndex >= 0 ? result.slice(commaIndex + 1) : result);
    };
    reader.onerror = () => reject(new Error("Could not read recorded audio."));
    reader.readAsDataURL(blob);
  });
}

/**
 * Send a recorded audio Blob to `POST /api/transcribe` for Gemini STT.
 */
export async function transcribeAudio({ audioBlob }) {
  if (!audioBlob || audioBlob.size === 0) {
    throw new Error("Recorded audio was empty. Please try speaking again.");
  }

  const audioBase64 = await blobToBase64(audioBlob);
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE_URL}/api/transcribe`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        audio_base64: audioBase64,
        mime_type: audioBlob.type || "audio/webm",
      }),
      signal: controller.signal,
    });

    const data = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(
        data?.detail ||
          `Voice transcription failed with status ${response.status}.`
      );
    }

    return (data?.transcript || "").trim();
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("Voice transcription timed out. Please try again.");
    }
    if (error instanceof TypeError) {
      throw new Error(
        `Unable to reach the FinBase API at ${getApiTargetLabel()}. Ensure the backend server is running.`
      );
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}
