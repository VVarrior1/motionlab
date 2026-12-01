// Swing camera flow with Chrome's fake camera fed from a golf clip. The sample clips are slowed
// down, too slow for the swing finder by design, so the test input is the face-on clip with every
// 4th frame kept (ffmpeg -vf "setpts=PTS/4" -r 30), which brings the downswing near real speed.
// Usage: node scripts/shots/swing-camera.mjs path/to/golf-face-on-x4.mjpeg   (dev server on :3610)
import { BASE, check, clickUntil, launch, openPage, shot } from "./lib.mjs";

const fake = process.argv[2];
if (!fake) throw new Error("pass the MJPEG file for the fake camera");
const browser = await launch({ fakeVideo: fake });
const { page, errors } = await openPage(browser, { width: 1440, height: 900 });
await page.goto(BASE, { waitUntil: "load" });
await clickUntil(page, page.getByRole("button", { name: "Use camera" }), page.getByRole("heading", { name: "Camera" }));
await page.waitForTimeout(2500);
const status = await page.getByRole("status").innerText();
console.log(`camera status: ${status}`);
await shot(page, "swing-camera-live-1440", false);
const result = page.locator("[data-result=swing]");
await result.waitFor({ timeout: 60_000 });
const d = await result.evaluate((el) => ({ ...el.dataset }));
const events = d.events.split(",").map(Number);
console.log(
  `camera capture: pose ${d.detected}/${d.frames}, events [${events}] from ${d.eventSource}, tempo ${Number(d.tempo).toFixed(2)}, ` +
    `downswing ${Number(d.downswing).toFixed(3)} s, view ${d.view}, ~${Number(d.fps).toFixed(1)} fps, backend ${d.backend}`,
);
check(events.length === 8 && events.every((f, i) => i === 0 || f >= events[i - 1]), "camera: 8 events in order");
await page.keyboard.press("6");
await page.waitForTimeout(600);
await shot(page, "swing-camera-result-1440");
check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join(" | ").slice(0, 400)}` : ""}`);
await browser.close();
