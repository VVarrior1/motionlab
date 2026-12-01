// Swing program on both golf samples at desktop and phone width.
// Asserts: > 90% of frames have a pose, 8 events in order. Prints tempo and timings.
// Usage: node scripts/shots/swing.mjs   (dev server on :3610)
import { BASE, check, checkNoSideScroll, clickUntil, launch, openPage, shot, waitForHydration } from "./lib.mjs";

const SAMPLES = [
  { id: "golf-face-on", button: /face-on sample/i },
  { id: "golf-down-the-line", button: /down the line sample/i },
];
const SIZES = [
  { name: "1440", width: 1440, height: 900 },
  { name: "390", width: 390, height: 844 },
];

const browser = await launch();
for (const size of SIZES) {
  const { page, errors } = await openPage(browser, size);
  await page.goto(BASE, { waitUntil: "load" });
  // Screenshots edit the DOM (caret hiding), so take them only after hydration.
  await waitForHydration(page, "main button");
  await shot(page, `empty-${size.name}`);
  for (const sample of SAMPLES) {
    await page.goto(BASE, { waitUntil: "load" });
    const t0 = Date.now();
    await clickUntil(page, page.getByRole("button", { name: sample.button }), page.getByRole("progressbar"));
    const result = page.locator("[data-result=swing]");
    await result.waitFor({ timeout: 120_000 });
    const wallS = (Date.now() - t0) / 1000;
    const d = await result.evaluate((el) => ({ ...el.dataset }));
    const frames = Number(d.frames);
    const detected = Number(d.detected);
    const events = d.events.split(",").map(Number);
    const label = `${sample.id} @${size.name}`;
    console.log(
      `${label}: pose ${detected}/${frames} (${((100 * detected) / frames).toFixed(1)}%), events [${events}] from ${d.eventSource}, ` +
        `tempo ${Number(d.tempo).toFixed(3)}, backswing ${Number(d.backswing).toFixed(3)} s, downswing ${Number(d.downswing).toFixed(3)} s, ` +
        `view ${d.view}, ${d.fps} fps, backend ${d.backend}, wall ${wallS.toFixed(1)} s`,
    );
    check(detected / frames > 0.9, `${label}: detection rate > 90%`);
    check(events.length === 8 && events.every((f, i) => i === 0 || f >= events[i - 1]), `${label}: 8 events in order`);
    // Jump to the top (key 4) so the screenshot shows the backswing hand path.
    await page.keyboard.press("4");
    await page.waitForTimeout(800);
    await shot(page, `swing-${sample.id}-${size.name}`);
    await checkNoSideScroll(page, label);
  }
  check(errors.length === 0, `no page errors @${size.name}${errors.length ? `: ${errors.join(" | ")}` : ""}`);
  await page.context().close();
}
await browser.close();
