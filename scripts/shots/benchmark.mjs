// Benchmark page: run the on-device measurement in headless Chrome and print what it measured.
// Usage: node scripts/shots/benchmark.mjs   (dev server on :3610)
import { BASE, check, checkNoSideScroll, clickUntil, launch, openPage, shot } from "./lib.mjs";

const browser = await launch();
for (const size of [
  { name: "1440", width: 1440, height: 900 },
  { name: "390", width: 390, height: 844 },
]) {
  const { page, errors } = await openPage(browser, size);
  await page.goto(`${BASE}/benchmark`, { waitUntil: "load" });
  await clickUntil(page, page.getByRole("button", { name: "Measure" }), page.locator("[data-bench=running]"), { waitMs: 3000 });
  const live = page.locator("[data-bench=done]");
  await live.waitFor({ timeout: 120_000 });
  const d = await live.evaluate((el) => ({ ...el.dataset }));
  console.log(
    `benchmark @${size.name}: backend ${d.backend}, inference median ${Number(d.inferenceMedian).toFixed(1)} ms, ` +
      `p95 ${Number(d.inferenceP95).toFixed(1)} ms, inference-only ${Number(d.inferenceFps).toFixed(0)} fps, ` +
      `file pass ${Number(d.fileFps).toFixed(0)} fps, event model ${Number(d.eventModelMs).toFixed(1)} ms, ` +
      `full analysis ${Number(d.analysisMs).toFixed(1)} ms`,
  );
  check(Number(d.inferenceMedian) > 0, `benchmark @${size.name}: measured`);
  await shot(page, `benchmark-${size.name}`);
  await checkNoSideScroll(page, `benchmark @${size.name}`);
  check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join(" | ").slice(0, 400)}` : ""}`);
  await page.context().close();
}
await browser.close();
