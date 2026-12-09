import "@testing-library/jest-dom/vitest";
import { afterEach, vi } from "vitest";
import { cleanup } from "@testing-library/react";

// Mock browser URL blob helpers & Image onload in jsdom
if (!globalThis.URL.createObjectURL) {
  globalThis.URL.createObjectURL = vi.fn(() => "blob:mock-preview-url");
}
if (!globalThis.URL.revokeObjectURL) {
  globalThis.URL.revokeObjectURL = vi.fn();
}

class MockImage {
  naturalWidth = 1024;
  naturalHeight = 768;
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  set src(val: string) {
    queueMicrotask(() => {
      if (val.includes("corrupt")) {
        this.onerror?.();
      } else {
        this.onload?.();
      }
    });
  }
}

Object.defineProperty(globalThis, "Image", {
  writable: true,
  value: MockImage,
});

afterEach(() => {
  cleanup();
});
