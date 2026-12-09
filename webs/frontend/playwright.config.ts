import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 45_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  retries: 0,
  reporter: "list",
  use: {
    baseURL: process.env.CIFAKER_E2E_BASE_URL || "http://127.0.0.1:5173",
    headless: true,
    channel: "chrome",
    viewport: { width: 1440, height: 900 },
    trace: "off",
  },
});
