const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const TOKEN_KEY = "promptcraft_token";

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export function formatApiError(data, status) {
  const detail = data?.detail ?? data?.message;

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const pathParts = Array.isArray(item.loc)
            ? item.loc.filter((part) => part !== "body" && part !== "query" && part !== "path")
            : [];
          const field = pathParts.length > 0 ? String(pathParts[pathParts.length - 1]).replace(/_/g, " ") : "";
          const msg = item.msg || "Invalid value";
          return field ? `${field.charAt(0).toUpperCase() + field.slice(1)}: ${msg}` : msg;
        }
        return null;
      })
      .filter(Boolean);

    if (messages.length > 0) {
      return messages.join(" • ");
    }
  }

  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }

  if (detail && typeof detail === "object") {
    return detail.message || detail.msg || `Request failed (${status})`;
  }

  return `Request failed (${status})`;
}

export async function apiRequest(path, { method = "GET", body, headers = {} } = {}) {
  const token = getStoredToken();
  const finalHeaders = {
    "Content-Type": "application/json",
    ...headers,
  };
  if (token) {
    finalHeaders.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers: finalHeaders,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });

  let data = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { detail: text } : null;
  }

  if (!response.ok) {
    if (response.status === 401) {
      setStoredToken(null);
    }
    throw new ApiError(formatApiError(data, response.status), response.status);
  }

  return data;
}
