import { apiRequest } from "./client";

export async function registerUser({ name, email, password }) {
  return apiRequest("/api/auth/register", {
    method: "POST",
    body: { name, email, password },
  });
}

export async function loginUser({ email, password }) {
  return apiRequest("/api/auth/login", {
    method: "POST",
    body: { email, password },
  });
}

export async function fetchCurrentUser() {
  return apiRequest("/api/auth/me");
}
