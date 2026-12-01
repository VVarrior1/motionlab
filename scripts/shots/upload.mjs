// Upload flow with any local video, as a visitor would use it. Optionally compares the events the
// browser pipeline finds with known frame labels (e.g. a GolfDB clip and its annotation).
// Usage: node scripts/shots/upload.mjs <video> [a,b,c,d,e,f,g,h]
import { basename, resolve } from "node:path";
import { BASE, check, launch, openPage, shot, waitForHydration } from "./lib.mjs";

const file = process.argv[2];
if (!file) throw new Error("usage: node scripts/shots/upload.mjs <video> [eight comma-separated label frames]");
const labels = process.argv[3]?.split(",").map(Number);

const browser = await launch();
const { page, errors } = await openPage(browser, { width: 1440, height: 900 });
await page.goto(BASE, { waitUntil: "load" });
await waitForHydration(page, "main button");
await page.locator('input[type="file"]').setInputFiles(resolve(file));
const result = page.locator("[data-result=swing]");
await result.waitFor({ timeout: 180_000 });
const d = await result.evaluate((el) => ({ ...el.dataset }));
const events = d.events.split(",").map(Number);
console.log(
  `${basename(file)}: pose ${d.detected}/${d.frames}, ${d.fps} fps, events [${events}] from ${d.eventSource}, ` +
    `tempo ${Number(d.tempo).toFixed(2)}, backswing ${Number(d.backswing).toFixed(3)} s, downswing ${Number(d.downswing).toFixed(3)} s, view ${d.view}`,
);
if (labels) {
  const diffs = events.map((f, i) => f - labels[i]);
  console.log(`  labels [${labels}], difference in frames [${diffs}]`);
}
check(events.length === 8, "8 events returned");
check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join(" | ")}` : ""}`);
await page.keyboard.press("6");
await page.waitForTimeout(600);
await shot(page, `upload-${basename(file).replace(/\W+/g, "-")}`);
await browser.close();
