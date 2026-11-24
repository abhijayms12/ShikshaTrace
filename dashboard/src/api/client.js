/**
 * API client for ShikshaTrace FastAPI backend.
 * Provides typed fetch helpers with OAuth Bearer JWT injection and error handling.
 */

const BASE_URL = import.meta.env.VITE_API_URL || "";
const AUTH_TOKEN_KEY = "shiksha_auth_token";

export class ApiError extends Error {
  constructor(message, status = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getAuthToken() {
  return localStorage.getItem(AUTH_TOKEN_KEY) || "";
}

export function setAuthToken(token) {
  if (token) {
    localStorage.setItem(AUTH_TOKEN_KEY, token);
  } else {
    localStorage.removeItem(AUTH_TOKEN_KEY);
  }
}

export function clearAuthToken() {
  localStorage.removeItem(AUTH_TOKEN_KEY);
}

function authHeaders(extra = {}) {
  const token = getAuthToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : { ...extra };
}

/**
 * Build the backend Google OAuth login redirect URL.
 */
export function getGoogleLoginUrl() {
  const backendBase = BASE_URL || "http://localhost:8000";
  const returnTo = encodeURIComponent(window.location.origin);
  return `${backendBase}/api/v1/auth/google/login?return_to=${returnTo}`;
}

/**
 * Handle HTTP response and return JSON or throw descriptive ApiError.
 */
async function handleResponse(response) {
  if (!response.ok) {
    let errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    try {
      const errorJson = await response.json();
      if (errorJson?.detail) {
        errorDetail =
          typeof errorJson.detail === "string"
            ? errorJson.detail
            : JSON.stringify(errorJson.detail);
      }
    } catch {
      // keep fallback text
    }
    throw new ApiError(errorDetail, response.status);
  }
  return response.json();
}

/**
 * Check backend OAuth configuration status.
 * GET /api/v1/auth/status
 */
export async function getAuthStatus() {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/auth/status`);
    return await handleResponse(res);
  } catch {
    return { provider: "google", oauth_configured: false, oauth_required: false };
  }
}

/**
 * Fetch the currently authenticated user profile from the Bearer JWT.
 * GET /api/v1/auth/me
 */
export async function getAuthMe() {
  const res = await fetch(`${BASE_URL}/api/v1/auth/me`, {
    headers: authHeaders(),
  });
  return await handleResponse(res);
}

/**
 * Notify backend of logout and clear local JWT.
 */
export async function logoutUser() {
  try {
    await fetch(`${BASE_URL}/api/v1/auth/logout`, {
      method: "POST",
      headers: authHeaders(),
    });
  } catch {
    // ignore network error on stateless logout
  } finally {
    clearAuthToken();
  }
}

/**
 * Evaluate a student's prompt and return pedagogical instructions and state updates.
 * POST /api/v1/evaluate-prompt
 */
export async function evaluatePrompt(studentId, prompt, historySummary = "") {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/evaluate-prompt`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        student_id: studentId,
        current_prompt: prompt,
        chat_history_summary: historySummary || "",
      }),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError("Failed to connect to ShikshaTrace backend. Please check that FastAPI is running on port 8000.");
  }
}

/**
 * Evaluate a photo of handwritten math steps (PNG/JPEG/WebP base64 data URL).
 * POST /api/v1/evaluate-image
 */
export async function evaluateImage(studentId, imageDataUrl, caption = "", historySummary = "") {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/evaluate-image`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        student_id: studentId,
        image_data_url: imageDataUrl,
        caption: caption || "",
        chat_history_summary: historySummary || "",
      }),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError("Failed to upload photo to ShikshaTrace backend. Please check that FastAPI is running on port 8000.");
  }
}

/**
 * Fetch a student's profile (mastery vector, XP, error streak, history).
 * GET /api/v1/student/{studentId}/profile
 */
export async function getStudentProfile(studentId) {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/student/${encodeURIComponent(studentId)}/profile`, {
      headers: authHeaders(),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError("Failed to fetch student profile from backend. Is port 8000 accessible?");
  }
}

/**
 * Reset a student's state to cold start.
 * POST /api/v1/student/{studentId}/reset
 */
export async function resetStudent(studentId) {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/student/${encodeURIComponent(studentId)}/reset`, {
      method: "POST",
      headers: authHeaders(),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError("Failed to reset student profile.");
  }
}

/**
 * Generate a warm, student-facing Socratic reply following pedagogical_instruction.
 * POST /api/v1/tutor-reply
 */
export async function fetchTutorReply(payload) {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/tutor-reply`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    return await handleResponse(res);
  } catch {
    return null;
  }
}
