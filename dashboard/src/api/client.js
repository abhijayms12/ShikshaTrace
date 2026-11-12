/**
 * API client for ShikshaTrace FastAPI backend.
 * Provides typed fetch helpers with robust error handling.
 */

const BASE_URL = import.meta.env.VITE_API_URL || "";

export class ApiError extends Error {
  constructor(message, status = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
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
        errorDetail = typeof errorJson.detail === "string" 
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
 * Evaluate a student's prompt and return pedagogical instructions and state updates.
 * POST /api/v1/evaluate-prompt
 */
export async function evaluatePrompt(studentId, prompt, historySummary = "") {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/evaluate-prompt`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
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
 * Fetch a student's profile (mastery vector, XP, error streak, history).
 * GET /api/v1/student/{studentId}/profile
 */
export async function getStudentProfile(studentId) {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/student/${encodeURIComponent(studentId)}/profile`);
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
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });
    return await handleResponse(res);
  } catch {
    return null;
  }
}

