import { chromium } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const BASE_URL = process.env.CIFAKER_E2E_BASE_URL || "http://127.0.0.1:5173";
const OUT_DIR = path.resolve(process.cwd(), "../docs/screenshots");
fs.mkdirSync(OUT_DIR, { recursive: true });

const VIEWPORTS = [
  { name: "desktop-1440x900", width: 1440, height: 900 },
  { name: "desktop-1536x960", width: 1536, height: 960 },
  { name: "desktop-1920x1080", width: 1920, height: 1080 },
  { name: "tablet-834x1194", width: 834, height: 1194 },
  { name: "mobile-390x844", width: 390, height: 844 },
];

async function run() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    // 1. Capture Empty State at 1440x900
    const emptyCtx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const emptyPage = await emptyCtx.newPage();
    await emptyPage.goto(`${BASE_URL}/analyze`, { waitUntil: "networkidle" });
    await emptyPage.waitForTimeout(400);
    await emptyPage.screenshot({ path: path.join(OUT_DIR, "analyze-empty-1440x900.png"), fullPage: false });
    await emptyCtx.close();

    // 2. Capture Populated Analyze Reference State across all 5 required viewports
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await ctx.newPage();
    await page.goto(`${BASE_URL}/analyze`, { waitUntil: "networkidle" });
    await page.getByTestId("sample-thumb-landscape").click();
    await page.getByTestId("selected-image-preview").waitFor({ state: "visible" });
    await page.getByTestId("analyze-image-button").click();
    await page.getByTestId("prediction-outcome").waitFor({ state: "visible", timeout: 25000 });
    await page.waitForTimeout(450);

    for (const vp of VIEWPORTS) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.waitForTimeout(300);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
      );
      console.log(`Viewport ${vp.name}: horizontalOverflow=${overflow}`);
      await page.screenshot({
        path: path.join(OUT_DIR, `analyze-${vp.name}.png`),
        fullPage: vp.width < 1024,
      });
    }

    // 3. Capture Compare, Robustness, and Research at 1440x900
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Compare" }).click();
    await page.getByTestId("run-compare-button").click();
    await page.getByTestId("compare-agreement-panel").waitFor({ state: "visible", timeout: 25000 });
    await page.waitForTimeout(350);
    await page.screenshot({ path: path.join(OUT_DIR, "compare-1440x900.png"), fullPage: false });

    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Robustness" }).click();
    await page.getByTestId("run-single-robustness-button").click();
    await page.getByText(/Transformed copy/i).waitFor({ state: "visible", timeout: 25000 });
    await page.waitForTimeout(450);
    await page.screenshot({ path: path.join(OUT_DIR, "robustness-1440x900.png"), fullPage: false });

    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Research" }).click();
    await page.getByTestId("research-benchmarks-section").waitFor({ state: "visible" });
    await page.waitForTimeout(450);
    await page.screenshot({ path: path.join(OUT_DIR, "research-1440x900.png"), fullPage: false });

    await ctx.close();
    console.log("Captured all visual validation screenshots into:", OUT_DIR);
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
