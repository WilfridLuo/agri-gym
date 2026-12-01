const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const root = path.resolve(__dirname, "..");
const data = JSON.parse(fs.readFileSync(path.join(root, "docs/data/trajectories.json"), "utf8"));
const base = process.env.DEMO_URL || "http://127.0.0.1:8767/";

async function main() {
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}),
    headless: true,
    args: ["--no-sandbox"]
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1024 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const ready = async () => {
    await page.locator("#replay:not([hidden])").waitFor();
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => {
      const image = document.querySelector("#step-image");
      return image.complete && image.naturalWidth > 0;
    });
  };
  const pause = async () => {
    if (await page.locator("#play").getAttribute("aria-label") === "Pause playback") await page.locator("#play").click();
  };
  const seek = async (value) => {
    await page.locator("#seek").evaluate((slider, next) => {
      slider.value = String(next);
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);
  };
  const noOverflow = async (description) => {
    const overflow = await page.evaluate(() => ({
      document: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      buttons: [...document.querySelectorAll(".case-picker button, .step-list button")]
        .filter((button) => button.scrollWidth > button.clientWidth + 1).map((button) => button.textContent)
    }));
    assert.ok(overflow.document <= 1, description + ": document overflow " + overflow.document);
    assert.deepEqual(overflow.buttons, [], description + ": button label overflow");
  };
  try {
    await page.goto(base);
    await ready();
    assert.equal(await page.locator("h1").textContent(), "AgriGym");
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Pause playback");
    await pause();
    await page.clock.install();
    await page.locator("#restart").click();
    await page.selectOption("#speed", "2");
    await page.clock.runFor(1100);
    assert.equal(await page.locator("#stage").getAttribute("data-phase"), "act");
    await page.clock.runFor(1000);
    assert.equal(await page.locator("#stage").getAttribute("data-phase"), "observe");
    await page.clock.runFor(1700);
    assert.equal(await page.locator("#step-count").textContent(), "2 / 5");
    await page.clock.runFor(14500);
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Play episode");
    assert.match(await page.locator("#playback-status").textContent(), /Episode complete/);
    assert.equal(await page.locator("#episode-details").getAttribute("open"), "");
    await page.clock.resume();
    console.log("PASS: timed action/observation phases, automatic step changes, and end of episode");

    for (const episode of data.cases) {
      await page.locator('[data-case="' + episode.key + '"]').click();
      await pause();
      for (let index = 0; index < episode.steps.length; index++) {
        const step = episode.steps[index];
        await page.locator("#step-list button").nth(index).click();
        await ready();
        assert.equal(await page.locator("#step-count").textContent(), (index + 1) + " / " + episode.steps.length);
        assert.equal(await page.locator("#action-name").textContent(), step.action + "()");
        assert.equal(await page.locator('[aria-current="step"]').count(), 1);
        const record = JSON.parse(await page.locator("#raw-output").textContent());
        assert.deepEqual(record.returned_feedback, step.feedback);
        assert.deepEqual(record.evidence_ledger, step.ledger);
        if (step.image) assert.ok((await page.locator("#step-image").getAttribute("src")).endsWith(step.image));
        for (const width of [320, 390, 700, 768, 1024, 1440, 1920]) {
          await page.setViewportSize({ width, height: 1000 });
          await noOverflow(episode.key + " step " + (index + 1) + " at " + width);
        }
      }
      assert.equal(await page.locator("#agent-answer").textContent(), episode.answer);
      assert.equal(await page.locator("#reference-answer").textContent(), episode.reference);
      assert.equal(await page.locator("#answer-score").textContent(), episode.scores.answer.toFixed(2) + " / 4");
      assert.equal(await page.locator("#process-score").textContent(), episode.scores.process.toFixed(2) + " / 6");
    }
    console.log("PASS: all 3 original cases / 15 steps, saved records and scores, 7 responsive widths");

    await page.setViewportSize({ width: 1440, height: 1024 });
    await page.goto(base + "#case=tomato&step=3");
    await ready();
    assert.match(await page.locator("#step-image").getAttribute("src"), /step-3-zoom/);
    await page.locator("#image-picker button").first().click();
    await ready();
    assert.match(await page.locator("#step-image").getAttribute("src"), /image_1/);
    await page.locator("#play").click();
    await page.locator("#expand-image").click({ force: true });
    assert.equal(await page.locator("#image-dialog").getAttribute("open"), "");
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Play episode");
    await page.keyboard.press("Escape");
    await page.waitForFunction(() => document.querySelector("#play").getAttribute("aria-label") === "Pause playback");
    await pause();
    await seek(1000);
    assert.equal(await page.locator("#step-count").textContent(), "5 / 5");
    await page.locator("#play").click();
    assert.equal(await page.locator("#step-count").textContent(), "1 / 5");
    await pause();
    await page.locator('#tab-tomato').focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await page.locator('#tab-pantry').getAttribute("aria-selected"), "true");
    await page.keyboard.press("End");
    assert.equal(await page.locator('#tab-mallow').getAttribute("aria-selected"), "true");
    console.log("PASS: original/output images, dialog pause/resume, seek, restart, and keyboard tabs");

    await page.goto(base + "#case=tomato&step=-20");
    await ready();
    assert.equal(await page.locator("#step-count").textContent(), "1 / 5");
    await page.goto(base + "#case=tomato&step=999");
    await ready();
    assert.equal(await page.locator("#step-count").textContent(), "5 / 5");
    await page.route("**/data/trajectories.json", (route) => route.abort());
    await page.goto(base);
    await page.getByRole("button", { name: "Try again" }).waitFor();
    assert.equal(await page.locator("#replay").isVisible(), false);
    await page.unroute("**/data/trajectories.json");
    await page.getByRole("button", { name: "Try again" }).click();
    await ready();
    await pause();
    assert.deepEqual(errors, []);

    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(base);
    await ready();
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Play episode");
    await page.locator("#restart").click();
    assert.equal(await page.locator("#play").getAttribute("aria-label"), "Play episode");
    assert.equal(await page.locator(".agent-avatar").evaluate((element) => element.getAnimations().length), 0);
    console.log("PASS: deep-link bounds, network error/retry, reduced motion, no JavaScript errors");

    await page.goto(base + "#case=tomato&step=2");
    await ready();
    await page.waitForFunction(() => document.querySelector("#step-count").textContent === "2 / 5");
    await seek(280);
    await page.mouse.move(0, 0);
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(root, "docs/assets/demo-preview.png"), fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(150);
    await page.screenshot({ path: "/tmp/agrigym-demo-mobile.png", fullPage: true });
    await page.locator("#step-list button").last().click();
    await page.screenshot({ path: "/tmp/agrigym-demo-mobile-answer.png", fullPage: true });
    console.log("Screenshots: docs/assets/demo-preview.png, /tmp/agrigym-demo-mobile.png");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
