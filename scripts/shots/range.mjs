// Range program on both sample clips (played in real time, like a camera) and, optionally, the
// arm-raise clip fed through Chrome's fake camera.
//
// The rep check: squat.mp4 shows 3 squats and arm-raise.mp4 2 raises of both arms, all of them
// complete. The counter must report exactly those, with nothing left unfinished at the end.
// Usage: node scripts/shots/range.mjs [path/to/arm-raise.mjpeg]   (dev server on :3610)
import { BASE, check, checkNoSideScroll, clickUntil, launch, openPage, shot } from "./lib.mjs";

const SAMPLES = [
  // Side-on: only the near (left) leg is visible, so only the left side counts.
  { id: "squat", button: /sample: squat/i, visible: { left: 3, right: 0 } },
  { id: "arm-raise", button: /sample: shoulder abduction/i, visible: { left: 2, right: 2 } },
];
const SIZES = [
  { name: "1440", width: 1440, height: 900 },
  { name: "390", width: 390, height: 844 },
];

async function readReps(page) {
  return page.locator("[data-range-status]").evaluate((el) => ({
    status: el.dataset.rangeStatus,
    left: Number(el.dataset.repsLeft),
    right: Number(el.dataset.repsRight),
    unfinishedLeft: el.dataset.unfinishedLeft === "true",
    unfinishedRight: el.dataset.unfinishedRight === "true",
  }));
}

const browser = await launch();
for (const size of SIZES) {
  for (const sample of SAMPLES) {
    const { page, errors } = await openPage(browser, size);
    await page.goto(`${BASE}/range`, { waitUntil: "load" });
    await clickUntil(page, page.getByRole("button", { name: sample.button }), page.locator("[data-range-status=running]"), { waitMs: 8000 });
    // Screenshot mid-clip, while an arc is on the body.
    await page.waitForTimeout(3500);
    const perf = (await page.locator('[aria-label="Pose model performance"]').innerText()).replace(/\s+/g, " ");
    await shot(page, `range-${sample.id}-${size.name}-live`);
    await page.locator("[data-range-status=ended]").waitFor({ timeout: 60_000 });
    const r = await readReps(page);
    console.log(
      `${sample.id} @${size.name}: finished reps L ${r.left} R ${r.right}, unfinished at end L ${r.unfinishedLeft} R ${r.unfinishedRight}; ` +
        `visible in clip L ${sample.visible.left} R ${sample.visible.right}; ${perf}`,
    );
    check(
      r.left === sample.visible.left && r.right === sample.visible.right && !r.unfinishedLeft && !r.unfinishedRight,
      `${sample.id} @${size.name}: finished reps match the reps visible in the clip`,
    );
    await shot(page, `range-${sample.id}-${size.name}`);
    await checkNoSideScroll(page, `${sample.id} @${size.name}`);
    check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join(" | ").slice(0, 400)}` : ""}`);
    await page.context().close();
  }
}
await browser.close();

const fake = process.argv[2];
if (fake) {
  // Chrome loops the fake camera file. Over 20 s at least two raises complete per side.
  const cam = await launch({ fakeVideo: fake });
  const { page, errors } = await openPage(cam, { width: 1440, height: 900 });
  await page.goto(`${BASE}/range`, { waitUntil: "load" });
  await clickUntil(page, page.getByRole("button", { name: "Use camera" }), page.locator("[data-range-status=running]"), { waitMs: 10000 });
  await page.waitForTimeout(20_000);
  const r = await readReps(page);
  const perf = (await page.locator('[aria-label="Pose model performance"]').innerText()).replace(/\s+/g, " ");
  console.log(`fake camera (arm-raise, looping): finished reps L ${r.left} R ${r.right} after 20 s; ${perf}`);
  check(r.left >= 2 && r.right >= 2, "fake camera: reps counted on both sides across loops");
  await shot(page, "range-camera-1440");
  check(errors.length === 0, `no page errors (camera)${errors.length ? `: ${errors.join(" | ").slice(0, 400)}` : ""}`);
  await cam.close();
}
