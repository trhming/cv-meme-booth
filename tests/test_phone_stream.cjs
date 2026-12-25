// Run with node tests/test_phone_stream.cjs. No camera or network required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../web/phone.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const presets = [...html.matchAll(/<option value="(\d+)x(\d+)"/g)];
assert.ok(presets.length >= 3);

async function checkStream(preset, frames) {
  const elements = {};
  const document = {
    addEventListener() {},
    getElementById(id) {
      return elements[id] ??= {
        addEventListener(event, handler) { this[event] = handler; },
        classList: { add() {}, remove() {}, toggle() {} },
        setAttribute() {},
      };
    },
  };
  const video = document.getElementById("video");
  const canvas = document.getElementById("canvas");
  const select = document.getElementById("resSel");
  select.value = preset;
  video.play = async () => {};
  canvas.getContext = () => ({ drawImage() {} });
  // Pause at JPEG encoding so each frame can be inspected before the next one.
  let encode;
  canvas.toBlob = callback => { encode = callback; };
  vm.runInNewContext(script, {
    document, performance, AbortController, setTimeout: queueMicrotask, clearTimeout,
    navigator: { mediaDevices: { getUserMedia: async () => ({ getVideoTracks: () => [] }) } },
    fetch: async () => ({ ok: false }),
    i18n: { selector: document.getElementById("langSelect"), captureNotice() {}, t: (_, w, h) => `${w}x${h}` },
  });
  for (const [vw, vh, w, h] of frames) {
    video.videoWidth = vw;
    video.videoHeight = vh;
    if (!encode) await elements.btnToggle.click();
    else {
      const resume = encode;
      encode = null;
      resume(null);
      await new Promise(setImmediate);
    }
    assert.ok(encode, "Expected a frame for JPEG encoding");
    assert.deepEqual([canvas.width, canvas.height], [w, h], preset);
    assert.equal(elements.statusText.textContent, `${w}x${h}`);
  }
}

(async () => {
  for (const [, width, height] of presets) {
    const w = Number(width), h = Number(height);
    await checkStream(`${w}x${h}`, [
      [h, w, h, w], [1920, 1080, w, h], [1080, 1920, h, w], [w, h, w, h],
    ]);
  }
  await checkStream("1280x720", [[960, 1280, 720, 960], [480, 640, 480, 640]]);
  console.log("[PASS] Phone stream presets, rotation, aspect ratio and status labels");
})();
