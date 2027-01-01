import { expect, test } from "@playwright/test";

test("workbench smoke: load, valid validate, negative PRF 422, orbit camera", async ({ page }) => {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  let allowIntentional422 = false;

  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });

  page.on("console", (msg) => {
    if (msg.type() !== "error") return;
    const text = msg.text();
    if (
      allowIntentional422 &&
      text.includes("Failed to load resource") &&
      text.includes("422")
    ) {
      return;
    }
    consoleErrors.push(text);
  });

  // Initial load
  await page.goto("/");
  await expect(page.getByText("API ONLINE")).toBeVisible({ timeout: 15_000 });
  await expect(page.getByTestId("preset-select")).toHaveValue("trihedral_spotlight");
  await expect(page.getByTestId("viewport-3d")).toBeVisible();
  await expect(page.getByTestId("sicd-viewer")).toContainText("AWAITING SIMULATION RUN");
  await expect(page.getByTestId("camera-readout")).toBeVisible();

  // Valid validate request
  const [validResp] = await Promise.all([
    page.waitForResponse(
      (resp) => resp.url().includes("/api/scenarios/validate") && resp.request().method() === "POST",
    ),
    page.getByTestId("validate-btn").click(),
  ]);
  expect(validResp.status()).toBe(200);
  await expect(page.getByTestId("validation-valid")).toBeVisible();
  await expect(page.getByTestId("validation-valid")).toContainText("VALIDATED · SCHEMA OK");

  // Invalid negative PRF -> intentional 422
  await page.getByTestId("input-prf").fill("-50");
  allowIntentional422 = true;
  const [invalidResp] = await Promise.all([
    page.waitForResponse(
      (resp) => resp.url().includes("/api/scenarios/validate") && resp.request().method() === "POST",
    ),
    page.getByTestId("validate-btn").click(),
  ]);
  expect(invalidResp.status()).toBe(422);
  await expect(page.getByTestId("validation-invalid")).toBeVisible();
  await expect(page.getByTestId("validation-invalid")).toContainText("422");
  await expect(page.getByTestId("error-prf")).toContainText("waveform.prf_hz");
  allowIntentional422 = false;

  // Orbit +90° button updates azimuth readout
  const readout = page.getByTestId("camera-readout");
  const beforeText = (await readout.textContent()) ?? "";
  const beforeMatch = beforeText.match(/AZ\s+(-?\d+)°/);
  expect(beforeMatch).not.toBeNull();

  await page.getByTestId("orbit-90-btn").click();
  await expect
    .poll(async () => {
      const afterText = (await readout.textContent()) ?? "";
      return afterText.match(/AZ\s+(-?\d+)°/)?.[1] ?? "";
    })
    .not.toBe(beforeMatch?.[1] ?? "");

  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
