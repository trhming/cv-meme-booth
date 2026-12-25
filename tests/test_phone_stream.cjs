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
  let busy = true;
  let cameraRequests = 0;
  let stopped = 0;
  const requests = [];
  const elements = {};
  const document = {
    addEventListener() {},
    getElementById(id) {
      return elements[id] ??= {
        addEventListener(event, handler) { this[event] = handler; },
        classList: { add() {}, remove() {}, toggle() {} },
        style: { setProperty(key, value) { this[key] = value; } },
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
    document, window: document, performance, AbortController, setTimeout: queueMicrotask, clearTimeout,
    navigator: { mediaDevices: { getUserMedia: async () => {
      cameraRequests++;
      return { getVideoTracks: () => [], getTracks: () => [{ stop() { stopped++; } }] };
    } } },
    fetch: async (url, options) => {
      if (url === "/phone/status") return { ok: true, json: async () => ({ stream_active: busy }) };
      requests.push([url, options.headers?.["X-Stream-Id"]]);
      if (url === "/phone/frame") return { status: 409 };
      return { ok: true, json: async () => ({ stream_id: "test" }) };
    },
    i18n: { selector: document.getElementById("langSelect"), captureNotice() {}, t: (msg, w, h) => h ? `${w}x${h}` : msg },
  });
  await elements.btnToggle.click();
  assert.equal(cameraRequests, 0);
  assert.match(elements.errBox.textContent, /Another phone/);
  busy = false;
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
    assert.equal(elements.preview.style["--preview-ratio"], vw / vh);
    assert.equal(elements.statusText.textContent, `${w}x${h}`);
  }
  await elements.btnPhoneRotate.click();
  select.change();
  await new Promise(setImmediate);
  assert.equal(cameraRequests, 2);
  assert.equal(stopped, 1);
  encode({}); // Simulate PC disconnect on the next upload.
  await new Promise(setImmediate);
  assert.equal(stopped, 2);
  assert.match(elements.errBox.textContent, /Disconnected/);
  assert.deepEqual(requests, [
    ["/phone/start", undefined], ["/phone/control", "test"],
    ["/phone/frame", "test"], ["/phone/stop", "test"],
  ]);
}

(async () => {
  for (const [, width, height] of presets) {
    const w = Number(width), h = Number(height);
    await checkStream(`${w}x${h}`, [
      [h, w, h, w], [1920, 1080, w, h], [1080, 1920, h, w], [w, h, w, h],
    ]);
  }
  await checkStream("1280x720", [[960, 1280, 720, 960], [480, 640, 480, 640]]);
  console.log("[PASS] Phone stream presets, rotation, aspect ratio, busy state and disconnect");
})();
