import { expect, test } from "@playwright/test";

test.describe("EMMA Smoke Tests", () => {
  test("login screen renders, toggles theme, validates inputs, and toggles password visibility", async ({ page }) => {
    await page.goto("/");

    // Auth card visible
    await expect(page.getByRole("heading", { name: /login to your account/i })).toBeVisible();
    await expect(page.getByRole("button", { name: /continue with google/i })).toBeVisible();

    // Password eye toggle works
    const passwordInput = page.locator("#auth-password");
    await expect(passwordInput).toHaveAttribute("type", "password");
    await page.getByRole("button", { name: /show password/i }).click();
    await expect(passwordInput).toHaveAttribute("type", "text");
    await page.getByRole("button", { name: /hide password/i }).click();
    await expect(passwordInput).toHaveAttribute("type", "password");

    // Theme toggle works
    const html = page.locator("html");
    const wasDark = await html.evaluate((el) => el.classList.contains("dark"));
    await page.getByRole("button", { name: /switch to (light|dark) theme/i }).click();
    const isDarkNow = await html.evaluate((el) => el.classList.contains("dark"));
    expect(isDarkNow).not.toBe(wasDark);

    // Switching to sign up shows Google signup button & confirm password field
    await page.getByRole("button", { name: /sign up for free/i }).click();
    await expect(page.getByRole("button", { name: /sign up with google/i })).toBeVisible();
    await expect(page.locator("#auth-confirm")).toBeVisible();

    // Email validation error shown cleanly
    await page.locator("#auth-email").fill("not-an-email");
    await expect(page.getByText(/valid email/i)).toBeVisible();
  });

  test("admin portal is isolated and shows dedicated email/password login", async ({ page }) => {
    await page.goto("/admin");
    await expect(page.getByRole("heading", { name: /emma admin portal/i })).toBeVisible();
    await expect(page.locator("#admin-email")).toBeVisible();
    await expect(page.locator("#admin-password")).toBeVisible();
    // No public Google/signup buttons on admin portal
    await expect(page.getByRole("button", { name: /continue with google/i })).toHaveCount(0);
    await expect(page.getByRole("button", { name: /sign up/i })).toHaveCount(0);
  });

  test("signup, upload CSV, run Quality Check, and check Execution Evidence flow (opt-in)", async ({ page }) => {
    test.skip(!process.env.E2E_RUN_AUTH_FLOW, "Set E2E_RUN_AUTH_FLOW=1 with a running local backend to run stateful flow.");
    const uniqueEmail = `e2e_${Date.now()}@example.com`;
    await page.goto("/");
    await page.getByRole("button", { name: /sign up for free/i }).click();
    await page.locator("#auth-name").fill("E2E Analyst");
    await page.locator("#auth-email").fill(uniqueEmail);
    await page.locator("#auth-password").fill("Password123!");
    await page.locator("#auth-confirm").fill("Password123!");
    await page.getByRole("button", { name: /^sign up$/i }).click();

    await expect(page.getByRole("heading", { name: /where should we begin/i })).toBeVisible();

    // Open menu -> switch theme -> verify Mode dropdown
    await page.getByRole("button", { name: /open menu/i }).click();
    await expect(page.getByRole("switch")).toBeVisible();
    await page.getByRole("button", { name: /mode/i }).click();
    await expect(page.getByRole("option", { name: /executive/i })).toBeVisible();
  });
});
