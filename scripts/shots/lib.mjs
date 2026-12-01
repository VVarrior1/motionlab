// Shared setup for the screenshot / end-to-end scripts: headless Chrome with the real GPU, a
// fake camera fed from a file when asked, console errors collected, screenshots in shots/.
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";

export const BASE = process.env.BASE_URL ?? "http://localhost:3610";
export const SHOTS = resolve(import.meta.dirname, "../../shots");
mkdirSync(SHOTS, { recursive: true });

export async function launch({ fakeVideo } = {}) {
  const args = [
    "--use-angle=metal",
    "--enable-gpu",
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    "--autoplay-policy=no-user-gesture-required",
  ];
  if (fakeVideo) args.push(`--use-file-for-fake-video-capture=${fakeVideo}`);
  return chromium.launch({
    executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless: true,
    args,
  });
}

export async function openPage(browser, { width, height }) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 2 });
  await context.grantPermissions(["camera"], { origin: BASE });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`console: ${m.text()}`);
  });
  return { page, errors };
}

/**
 * Click until the page reacts. A click that lands before React has hydrated does nothing, and
 * hydration time varies with the dev server, so retry instead of guessing a delay.
 */
export async function clickUntil(page, locator, reacted, { tries = 10, waitMs = 1500 } = {}) {
  for (let i = 0; i < tries; i++) {
    await locator.click();
    try {
      await reacted.waitFor({ timeout: waitMs });
      return;
    } catch {
      // not hydrated yet; try again
    }
  }
  throw new Error("the page never reacted to the click");
}

/** Wait until client components have hydrated (React attaches its fiber keys to DOM nodes). */
export async function waitForHydration(page, selector = "main") {
  await page.waitForFunction(
    (sel) => {
      const el = document.querySelector(sel);
      return !!el && Object.keys(el).some((k) => k.startsWith("__reactFiber"));
    },
    selector,
    { timeout: 30_000 },
  );
}

export function shot(page, name, fullPage = true) {
  return page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage });
}

/** The page must not scroll sideways at any width. */
export async function checkNoSideScroll(page, label) {
  const { scroll, vw } = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    vw: document.documentElement.clientWidth,
  }));
  check(scroll <= vw, `${label}: no horizontal scroll (${scroll} <= ${vw})`);
}

export function check(condition, message) {
  if (!condition) {
    console.error(`FAIL ${message}`);
    process.exitCode = 1;
  } else {
    console.log(`ok   ${message}`);
  }
}
