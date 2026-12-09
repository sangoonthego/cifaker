import type { ApiErrorBody } from "@/types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly details: Record<string, unknown>;

  constructor(status: number, errorCode: string, message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.errorCode = errorCode;
    this.details = details;
  }
}

export async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiClientError(
      0,
      "NETWORK_ERROR",
      "Unable to reach the Cifaker FastAPI backend. Ensure the server is running on http://127.0.0.1:8000.",
    );
  }

  if (!response.ok) {
    let parsed: Partial<ApiErrorBody> | null = null;
    try {
      parsed = (await response.json()) as Partial<ApiErrorBody>;
    } catch {
      parsed = null;
    }
    throw new ApiClientError(
      response.status,
      parsed?.error_code || `HTTP_${response.status}`,
      parsed?.message || response.statusText || "Request failed.",
      parsed?.details || {},
    );
  }

  return (await response.json()) as T;
}
