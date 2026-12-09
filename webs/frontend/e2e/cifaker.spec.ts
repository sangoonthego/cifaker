import { expect, test } from "@playwright/test";

test.describe("Cifaker End-to-End Workflow (Fixture Checkpoint Backend)", () => {
  test("Analyze -> select sample -> predict -> saved history -> Compare -> Robustness -> Research", async ({
    page,
  }) => {
    await page.goto("/analyze");

    // 1. Editorial header & empty state visible
    await expect(page.getByRole("heading", { name: "Look beyond the pixels." })).toBeVisible();
    await expect(page.getByTestId("no-image-state")).toBeVisible();
    await expect(page.getByTestId("analyze-image-button")).toBeDisabled();

    // 2. Select mountain landscape sample image
    await page.getByTestId("sample-thumb-landscape").click();
    await expect(page.getByTestId("selected-image-preview")).toBeVisible();
    await expect(page.getByTestId("image-metadata-bar")).toContainText("landscape.jpg");

    // 3. Unavailable architecture (DenseNet121) honestly disables inference
    await page.getByTestId("model-card-densenet121").click();
    await expect(page.getByTestId("analyze-image-button")).toBeDisabled();
    await expect(page.getByTestId("model-unavailable-state")).toBeVisible();

    // 4. Select available ResNet50 fixture checkpoint and execute real backend inference
    await page.getByTestId("model-card-resnet50").click();
    await expect(page.getByTestId("analyze-image-button")).toBeEnabled();
    await page.getByTestId("analyze-image-button").click();

    await expect(page.getByTestId("prediction-outcome")).toBeVisible();
    await expect(page.getByTestId("primary-score-value")).toContainText("%");
    await expect(page.getByTestId("primary-score-caption")).toHaveText("Predicted class score");
    await expect(page.getByTestId("classification-label")).toContainText(
      /Likely (AI-generated|real)/,
    );

    // 5. Confirm saved analysis persisted in SQLite via Saved Analyses section
    const historyBtn = page.getByTestId("saved-history-section").getByRole("button").first();
    await expect(historyBtn).toContainText(/[1-9]/);
    await historyBtn.click();
    await expect(page.getByTestId("saved-history-section")).toContainText("landscape.jpg");

    // 6. Navigate to Compare -> verify active image remains selected!
    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Compare" }).click();
    await expect(page).toHaveURL(/\/compare/);
    await expect(page.getByTestId("compare-active-image")).toBeVisible();
    await page.getByTestId("run-compare-button").click();
    await expect(page.getByTestId("compare-agreement-panel")).toBeVisible();

    // 7. Navigate to Robustness -> verify active image remains selected and run perturbation
    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Robustness" }).click();
    await expect(page).toHaveURL(/\/robustness/);
    await page.getByTestId("run-single-robustness-button").click();
    await expect(page.getByText(/Transformed copy/i)).toBeVisible();

    // 8. Navigate to Research -> verify real dev benchmarks & locked test sets disclosure
    await page.getByRole("navigation", { name: "Primary navigation" }).getByRole("link", { name: "Research" }).click();
    await expect(page).toHaveURL(/\/research/);
    await expect(page.getByTestId("research-benchmarks-section")).toBeVisible();
    await expect(page.getByText(/LOCKED/i).first()).toBeVisible();
  });
});
