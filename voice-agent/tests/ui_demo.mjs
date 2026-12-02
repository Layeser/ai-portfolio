// Drives the real interface with Chromium's fake microphone (a WAV file): one spoken turn, two typed turns, a
// confirmation, then screenshots. Not part of the unit tests (needs the server, the GPU and a Groq key).
//   node tests/ui_demo.mjs http://127.0.0.1:7870 data/demo_fr.wav reports/figures
import { chromium } from "playwright";

const [url, wav, out] = process.argv.slice(2);
const browser = await chromium.launch({
  args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
         `--use-file-for-fake-audio-capture=${wav}%noloop`, "--autoplay-policy=no-user-gesture-required"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
const errors = [];
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
page.on("pageerror", (e) => errors.push(String(e)));
await page.goto(url);
await page.waitForFunction(() => document.querySelector("#models .pill")?.textContent.startsWith("ASR"));

const waitIdle = () => page.waitForFunction(() => !document.querySelector("#mic").classList.contains("busy")
  && document.querySelector("#status").textContent === "Ready", null, { timeout: 60000 });

// 1. spoken, French
await page.click("#mic");
await page.waitForTimeout(3900);
await page.click("#mic");
await waitIdle();

// 2. typed, English
await page.fill("#text", "What do I have tomorrow?");
await page.press("#text", "Enter");
await waitIdle();

// 3. typed, French, sensitive: confirmation card
await page.fill("#text", "Supprime la tâche sur le contrat Dupont");
await page.press("#text", "Enter");
await page.waitForSelector(".confirm .yes:not([disabled])", { timeout: 60000 });
await page.screenshot({ path: `${out}/ui_confirm.png` });
await page.click(".confirm .yes");
await page.waitForFunction(() => document.querySelectorAll(".msg.bot").length >= 3, null, { timeout: 60000 });
await waitIdle();
await page.screenshot({ path: `${out}/ui.png` });

await page.click('.tab[data-tab="workspace"]');
await page.screenshot({ path: `${out}/ui_workspace.png` });

const heard = await page.$$eval(".msg.user", (ns) => ns.map((n) => n.firstChild.textContent));
const answers = await page.$$eval(".msg.bot", (ns) => ns.map((n) => n.firstChild.textContent));
console.log(JSON.stringify({ heard, answers, errors }, null, 1));

await page.setViewportSize({ width: 390, height: 844 });
await page.click('.tab[data-tab="trace"]');
const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
console.log("mobile horizontal overflow:", overflow);
await browser.close();
